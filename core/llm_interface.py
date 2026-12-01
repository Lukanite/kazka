"""
Language Model Interface module for communication with LLM APIs.
Handles requests to various LLM providers and manages conversation context.
"""

import requests
import socket
import json
import time
import uuid
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Callable, Dict, List, Optional, Any, Generator, TYPE_CHECKING
from dataclasses import dataclass, field
from abc import ABC
from core.config import config
from core.tool_manager import ToolManager

if TYPE_CHECKING:
    from core.turn import TurnState, CancelToken


# Transport for both providers shares the token of the current turn worker.
_chat_cancel = ContextVar("chat_cancel", default=None)


def _body_read_interrupter(raw, cleanup: ExitStack) -> Optional[Callable[[], None]]:
    """
    Build a callable that unblocks a thread reading ``raw``'s body, or None.

    urllib3 2.3+ has HTTPResponse.shutdown(). Older urllib3 (1.26 on the Pi)
    only exposes fileno(), so duplicate it while the response still owns it:
    Stop then never acts on a descriptor that was closed and reused.
    shutdown() acts on the socket, not the descriptor, so shutting down the
    duplicate interrupts the original read, and closing the duplicate (via
    ``cleanup``) leaves the connection alone.

    Linux and macOS wake a blocked recv() on shutdown. Windows doesn't, so
    there the read timeout bounds an abandoned request.
    """
    shutdown = getattr(raw, "shutdown", None)
    if not callable(shutdown):
        try:
            # The family only labels the Python object; shutdown() is a
            # syscall on the descriptor, so IPv6 connections work too.
            sock = socket.fromfd(raw.fileno(), socket.AF_INET, socket.SOCK_STREAM)
        except (AttributeError, OSError, ValueError):
            return None  # No live socket; the read timeout still applies
        cleanup.callback(sock.close)
        shutdown = lambda: sock.shutdown(socket.SHUT_RD)

    def interrupt():
        try:
            shutdown()
        except Exception:
            # Already closed by the peer or reader, or (urllib3 2.x) the body
            # was fully read and the connection released to the pool.
            pass

    return interrupt


def new_message_id() -> str:
    """Identifier tying streamed ContentChunks to the HistoryMessage they become."""
    return uuid.uuid4().hex[:12]


# Appended to interrupted assistant text when sent to the model (see the
# system prompt), so it can tell being cut off from a deliberately short reply.
INTERRUPTED_MARKER = "[interrupted by the user]"


# ============================================================================
# Response Event Classes
# ============================================================================

@dataclass
class ResponseEvent(ABC):
    """Base class for all LLM response events."""
    pass


@dataclass
class ContentChunk(ResponseEvent):
    """
    Text content chunk (streaming) or complete message (non-streaming).

    is_final semantics:
    - True: This is a coherent, complete block of text ready to speak/display
    - False: Intermediate streaming chunk, buffer until is_final=True

    Use Complete event to signal end of conversation turn.

    message_id is set by ConversationManager and matches the message_id of
    the HistoryMessage this text ends up in, so outputs can refer to it.
    """
    content: str
    is_final: bool = False
    message_id: Optional[str] = None

    def __bool__(self):
        """Allow truth testing - empty content is falsy."""
        return bool(self.content)


@dataclass
class ToolCallsRequested(ResponseEvent):
    """LLM has requested one or more tool calls."""
    tool_calls: List[Dict]  # OpenAI format tool calls
    pre_tool_content: Optional[str] = None  # Any text before tool calls


@dataclass
class ToolExecuting(ResponseEvent):
    """About to execute a tool."""
    tool_name: str
    tool_args: str  # JSON string of arguments
    tool_call_id: str = ""  # Pairs with the matching ToolResult


@dataclass
class ToolResult(ResponseEvent):
    """Tool execution completed."""
    tool_name: str
    result: str
    success: bool
    tool_call_id: str = ""  # Pairs with the originating ToolExecuting


@dataclass
class ThinkingChunk(ResponseEvent):
    """Reasoning/thinking content from the LLM."""
    content: str


@dataclass
class Continuation(ResponseEvent):
    """Querying LLM again after tool execution."""
    pass


@dataclass
class Complete(ResponseEvent):
    """Conversation turn is complete (no more events)."""
    pass


# ============================================================================
# Conversation History
# ============================================================================

@dataclass
class HistoryMessage:
    """
    A single entry in the LLM conversation history.

    History is stored in one backend-neutral shape; each LLMInterface
    serializes it to its own wire format in _serialize_history():
    - roles: "user", "assistant", "tool" (one per tool result), and "system"
      for mid-conversation platform notifications such as a self-wake firing
    - content: str, or a list of {"type": "text", "text": ...} and
      {"type": "image", "media_type": ..., "data": <base64>} blocks
    - tool calls: OpenAI-style dicts on assistant messages
    """
    role: str
    content: Any  # str, or list of neutral text/image blocks (see above)
    tool_calls: Optional[List[Dict]] = None  # OpenAI-style tool calls on assistant messages
    tool_call_id: Optional[str] = None       # Set on role="tool" messages
    source: Optional[str] = None             # Input source (VAD/PTT/TEXT/WEB) on user messages
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    message_id: str = field(default_factory=new_message_id)  # Matches ContentChunk.message_id
    interrupted: bool = False                # Assistant text cut off by a cancellation
    # Memories recalled for this user turn: [{"id": memory id, "line": shown text}].
    # Sent after the user's words as a [RECALL] note (see core/recall.py).
    recall: Optional[List[Dict]] = None

    def api_role(self) -> str:
        """
        Role as the model should see it. System notifications go out as
        user text: Anthropic has no mid-conversation system role, and some
        OpenAI-compatible chat templates reject one.
        """
        return "user" if self.role == "system" else self.role

    def api_content(self) -> Any:
        """
        Content as the model should see it: prefixed with a "[SOURCE]" tag
        when the message has an input source, or "[SYSTEM]" for system
        notifications (see the system prompt). Interrupted assistant text
        ends with INTERRUPTED_MARKER, and recalled memories follow the
        user's words as a [RECALL] note. The stored content stays untagged,
        so logs and UIs see the raw text.
        """
        if self.role == "assistant" and self.interrupted and isinstance(self.content, str):
            return f"{self.content.rstrip()} {INTERRUPTED_MARKER}" if self.content.strip() \
                else INTERRUPTED_MARKER
        content = self._tagged_content()
        if not self.recall:
            return content
        from core.recall import format_recall_note
        note = format_recall_note(self.recall)
        if isinstance(content, str):
            return f"{content}\n\n{note}" if content else note
        if isinstance(content, list):
            return list(content) + [{"type": "text", "text": note}]
        return content

    def _tagged_content(self) -> Any:
        """Content with its "[SOURCE]" or "[SYSTEM]" tag, if it has one."""
        tag_name = "SYSTEM" if self.role == "system" else self.source
        if not tag_name:
            return self.content
        tag = f"[{tag_name}]"
        if isinstance(self.content, str):
            return f"{tag} {self.content}" if self.content else tag
        if isinstance(self.content, list):
            blocks = list(self.content)
            if blocks and isinstance(blocks[0], dict) and blocks[0].get("type") == "text":
                blocks[0] = {**blocks[0], "text": f"{tag} {blocks[0].get('text', '')}"}
            else:
                blocks.insert(0, {"type": "text", "text": tag})
            return blocks
        return self.content

    def extract_text(self) -> str:
        """
        Pull plain text out of this message's content.

        Handles both string content and content-block lists (extracting only
        ``text`` blocks; image blocks are skipped).
        """
        content = self.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text:
                        parts.append(text)
            return " ".join(parts)
        return ""


class LLMInterface:
    """
    Interface for communicating with Language Model APIs.

    This class provides a standardized way to communicate with various LLM APIs,
    handling requests, responses, and error cases.
    """

    def __init__(self, api_url: Optional[str] = None, model: Optional[str] = None, system_prompt: Optional[str] = None):
        """
        Initialize LLM interface.

        Args:
            api_url: API endpoint URL
            model: Model name to use
            system_prompt: System prompt for the conversation
        """
        self.api_url = api_url or config.network.api_url
        self.model = model or config.network.model
        self.api_key = config.network.api_key
        self.system_prompt = system_prompt or config.assistant.get_system_prompt()

    def _build_query_payload(self, user_message: Optional[str], conversation_history: Optional[List[HistoryMessage]] = None, tools: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        Build the API request payload (shared by all query methods).

        Args:
            user_message: User's message to send to the LLM (None for continuation queries)
            conversation_history: Optional conversation history to include
            tools: Optional list of tools in OpenAI format for function calling

        Returns:
            Dictionary representing the API request payload
        """
        messages = []

        # Add system prompt
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        # Add conversation history if provided (serialize to OpenAI shape)
        if conversation_history:
            messages.extend(self._serialize_history(conversation_history))

        # Add current user message if provided (None or "" means no new user turn)
        if user_message:
            messages.append({"role": "user", "content": user_message})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False  # Will be overridden by caller
        }

        # Add max_tokens for chat queries if configured: the answer limit,
        # plus room for thinking when it's on (reasoning counts toward max_tokens)
        if config.assistant.max_chat_tokens:
            payload["max_tokens"] = config.assistant.max_chat_tokens + (
                config.assistant.thinking_budget if config.assistant.enable_thinking_mode else 0)

        # Add tools if provided (OpenAI function calling format)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        # Add thinking mode configuration if available
        if config.assistant.enable_thinking_mode:
            payload["chat_template_kwargs"] = {"enable_thinking": True}

        # Merge user-supplied passthrough params last so they can override defaults
        if config.network.extra_body:
            payload.update(config.network.extra_body)

        return payload

    def _serialize_history(self, conversation_history: List[HistoryMessage]) -> List[Dict[str, Any]]:
        """
        Convert neutral conversation history to OpenAI Chat Completions messages.

        Args:
            conversation_history: List of HistoryMessage entries

        Returns:
            OpenAI-style message list (without the system prompt)
        """
        messages = []
        for msg in conversation_history:
            d: Dict[str, Any] = {"role": msg.api_role()}
            # Omit content when empty on tool-call assistant messages (some
            # APIs are picky about an empty "content" alongside tool_calls).
            content = msg.api_content()
            if content or msg.tool_calls is None:
                if isinstance(content, list):
                    content = [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{b.get('media_type', 'image/jpeg')};base64,{b['data']}"},
                        } if b.get("type") == "image" else b
                        for b in content
                    ]
                d["content"] = content
            if msg.tool_calls is not None:
                d["tool_calls"] = msg.tool_calls
            if msg.tool_call_id is not None:
                d["tool_call_id"] = msg.tool_call_id
            messages.append(d)
        return messages

    def _make_request(self, payload: Dict[str, Any]) -> requests.Response:
        """
        Make HTTP request to the LLM API using default URL.

        Args:
            payload: Request payload

        Returns:
            requests.Response object

        Raises:
            requests.RequestException: If the request fails
        """
        return self._make_request_to_url(payload, self.api_url)

    def _build_headers(self) -> Dict[str, str]:
        """Build HTTP headers, including Authorization if an API key is configured."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @contextmanager
    def _chat_response(self, url, payload, headers):
        token = _chat_cancel.get()
        if token is not None and token.cancelled:
            raise requests.RequestException("Turn cancelled")
        # Ask for headers first even for a JSON response. This lets cancel
        # interrupt a blocked body read in either protocol mode.
        with requests.post(url, json=payload, headers=headers, stream=True,
                           timeout=(10.0, config.network.read_timeout_seconds)) as response:
            with ExitStack() as cleanup:
                if token is not None:
                    interrupt = _body_read_interrupter(response.raw, cleanup)
                    if interrupt is not None:
                        token.set_interrupt(interrupt)
                        cleanup.callback(token.set_interrupt, None)
                yield response

    def _make_request_to_url(self, payload: Dict[str, Any], url: str) -> requests.Response:
        """
        Make HTTP request to the LLM API using specified URL.

        Args:
            payload: Request payload
            url: API endpoint URL to use

        Returns:
            requests.Response object

        Raises:
            requests.RequestException: If the request fails
        """
        headers = self._build_headers()

        try:
            with self._chat_response(url, payload, headers) as response:
                print(f"   🔍 HTTP Status: {response.status_code}")
                if response.status_code != 200:
                    print(f"   🔍 Response body: {response.text[:200]}...")
                response.raise_for_status()
                # Cache the JSON body before closing the response.
                _ = response.content
                return response
        except requests.exceptions.ConnectionError:
            raise requests.RequestException("Failed to connect to LLM API")
        except requests.exceptions.HTTPError as e:
            raise requests.RequestException(f"HTTP error: {e.response.status_code} - {e.response.text}")

    def _parse_response(self, response: requests.Response) -> Dict[str, Any]:
        """
        Parse the API response to extract message content and tool calls.

        Args:
            response: HTTP response from the API

        Returns:
            Dictionary with 'content' (str or None) and optionally 'tool_calls' (list)

        Raises:
            ValueError: If response format is unexpected
        """
        try:
            response_data = response.json()

            result = {'content': None}

            # Handle OpenAI-compatible format
            if 'choices' in response_data and len(response_data['choices']) > 0:
                message = response_data['choices'][0]['message']

                # Content may be None if there are tool calls
                if 'content' in message:
                    result['content'] = message['content']

                # Extract reasoning/thinking content if present.
                # OpenRouter uses 'reasoning'; vLLM/DeepSeek-style servers use 'reasoning_content'.
                reasoning = message.get('reasoning_content') or message.get('reasoning')
                if reasoning:
                    result['reasoning_content'] = reasoning

                # Check for tool calls
                if 'tool_calls' in message and message['tool_calls']:
                    result['tool_calls'] = message['tool_calls']

                return result

            # Handle direct message format
            elif 'message' in response_data:
                message = response_data['message']

                if 'content' in message:
                    result['content'] = message['content']

                # Extract reasoning/thinking content if present.
                # OpenRouter uses 'reasoning'; vLLM/DeepSeek-style servers use 'reasoning_content'.
                reasoning = message.get('reasoning_content') or message.get('reasoning')
                if reasoning:
                    result['reasoning_content'] = reasoning

                if 'tool_calls' in message and message['tool_calls']:
                    result['tool_calls'] = message['tool_calls']

                return result

            # Handle direct content format
            elif 'content' in response_data:
                result['content'] = response_data['content']
                return result

            else:
                raise ValueError("Unexpected response format")

        except json.JSONDecodeError:
            raise ValueError("Failed to parse JSON response")

    def _handle_complete_response(self, payload: Dict[str, Any]) -> Generator[ResponseEvent, None, None]:
        """
        Handle non-streaming response as a single-event stream.

        Args:
            payload: Request payload (with stream=False)

        Yields:
            ResponseEvent subclasses
        """
        response = self._make_request(payload)
        response_data = self._parse_response(response)

        content = response_data.get('content')
        reasoning_content = response_data.get('reasoning_content')
        tool_calls = response_data.get('tool_calls')

        if content:
            content = content.strip()

        # Emit thinking content if present
        if reasoning_content:
            yield ThinkingChunk(content=reasoning_content)

        # If we have tool calls, emit ToolCallsRequested
        if tool_calls:
            yield ToolCallsRequested(
                tool_calls=tool_calls,
                pre_tool_content=content
            )
        # Otherwise emit content (or empty content) followed by Complete
        elif content:
            yield ContentChunk(
                content=content,
                is_final=True
            )
            yield Complete()
        else:
            # Empty response
            yield ContentChunk(
                content="",
                is_final=True
            )
            yield Complete()

    def _handle_streaming_response(self, payload: Dict[str, Any]) -> Generator[ResponseEvent, None, None]:
        """
        Handle streaming response as multiple events.

        Args:
            payload: Request payload (with stream=True)

        Yields:
            ResponseEvent subclasses
        """
        headers = self._build_headers()

        try:
            with self._chat_response(self.api_url, payload, headers) as response:
                response.raise_for_status()

                accumulated_content = ""
                tool_calls_accumulator = []

                for line in response.iter_lines():
                    if not line:
                        continue

                    # Decode line
                    line_text = line.decode('utf-8')

                    # Skip non-data lines
                    if not line_text.startswith('data: '):
                        continue

                    # Extract JSON data
                    data_str = line_text[6:]  # Remove 'data: ' prefix

                    # Check for stream end
                    if data_str.strip() == '[DONE]':
                        # Emit final event
                        if tool_calls_accumulator:
                            yield ToolCallsRequested(
                                tool_calls=tool_calls_accumulator,
                                pre_tool_content=accumulated_content if accumulated_content else None
                            )
                        else:
                            yield Complete()
                        return

                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    # Extract delta from response
                    if 'choices' in data and len(data['choices']) > 0:
                        choice = data['choices'][0]
                        delta = choice.get('delta', {})

                        # Handle thinking/reasoning chunks.
                        # OpenRouter streams 'reasoning'; others use 'reasoning_content'.
                        reasoning_delta = delta.get('reasoning_content') or delta.get('reasoning')
                        if reasoning_delta:
                            yield ThinkingChunk(content=reasoning_delta)

                        # Handle content chunks
                        if 'content' in delta and delta['content']:
                            chunk = delta['content']
                            accumulated_content += chunk
                            yield ContentChunk(content=chunk)

                        # Handle tool calls (accumulate them)
                        if 'tool_calls' in delta:
                            for tc in delta['tool_calls']:
                                idx = tc.get('index', 0)
                                # Extend list if needed
                                while len(tool_calls_accumulator) <= idx:
                                    tool_calls_accumulator.append({
                                        'id': '',
                                        'type': 'function',
                                        'function': {'name': '', 'arguments': ''}
                                    })
                                # Accumulate tool call data
                                if 'id' in tc:
                                    tool_calls_accumulator[idx]['id'] = tc['id']
                                if 'function' in tc:
                                    if tc['function'].get('name'):
                                        tool_calls_accumulator[idx]['function']['name'] += tc['function']['name']
                                    if tc['function'].get('arguments'):
                                        tool_calls_accumulator[idx]['function']['arguments'] += tc['function']['arguments']

                        # Check for finish reason
                        if choice.get('finish_reason'):
                            if tool_calls_accumulator:
                                yield ToolCallsRequested(
                                    tool_calls=tool_calls_accumulator,
                                    pre_tool_content=accumulated_content if accumulated_content else None,
                                )
                            else:
                                yield Complete()
                            return

                # If we exit the loop without a finish signal, send final
                if tool_calls_accumulator:
                    yield ToolCallsRequested(
                        tool_calls=tool_calls_accumulator,
                        pre_tool_content=accumulated_content if accumulated_content else None,
                    )
                else:
                    yield Complete()

        except requests.exceptions.ConnectionError:
            raise requests.RequestException("Failed to connect to LLM API")
        except requests.exceptions.HTTPError as e:
            raise requests.RequestException(f"HTTP error: {e.response.status_code} - {e.response.text}")

    def query(self, user_message: Optional[str] = None, conversation_history: Optional[List[HistoryMessage]] = None, tools: Optional[List[Dict]] = None, streaming: bool = False) -> Generator[ResponseEvent, None, None]:
        """
        Unified query method for all LLM interactions.

        This method ALWAYS returns a generator that yields ResponseEvent objects.
        Both streaming and non-streaming modes use the same event-based interface.

        Handles:
        - Normal queries: user_message="hello"
        - Continuations: user_message=None (uses history as-is)
        - With/without tools: tools parameter for cache alignment
        - System-initiated: user_message="" (empty string, not None)

        Args:
            user_message: User's message (None for continuation, "" for system-initiated, normal string otherwise)
            conversation_history: Optional conversation history
            tools: Optional list of tools in OpenAI format (for cache alignment with warmup)
            streaming: If True, streams content chunks. If False, yields complete response.

        Yields:
            ResponseEvent subclasses (ContentChunk, ToolCallsRequested, Complete)
        """
        print(f"   [Brain] {'Streaming from' if streaming else 'Sending to'} {self.model}...")
        
        payload = self._build_query_payload(user_message, conversation_history, tools)
        payload["stream"] = streaming

        if streaming:
            yield from self._handle_streaming_response(payload)
        else:
            yield from self._handle_complete_response(payload)


    def query_chat_for_task(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """
        One-shot LLM query for background tasks (memory extraction, ranking, etc.).

        Uses this instance's system prompt as-is — callers that need a neutral
        task prompt should initialize the LLMInterface with one.

        Always streams, so the read timeout measures how long the server has
        gone silent rather than how long the whole answer takes: a slow model
        keeps going, a hung request still fails. Thinking and token limits
        follow the [memory] settings, not the conversation's.

        Args:
            prompt: Direct prompt to send to the model
            max_tokens: Answer token limit (overrides config.memory.max_task_tokens);
                the thinking budget is added on top when thinking is on

        Returns:
            LLM's response text, or '' if the request failed
        """
        print(f"   [Brain] Streaming background task from {self.model}...")
        start = time.monotonic()
        text_parts: List[str] = []
        thinking_chars = 0

        try:
            payload = self._build_query_payload(prompt, conversation_history=None, tools=None)
            payload["stream"] = True
            answer_tokens = max_tokens if max_tokens is not None else (
                config.memory.max_task_tokens or config.assistant.max_chat_tokens)
            self._apply_task_limits(payload, answer_tokens)

            for event in self._handle_streaming_response(payload):
                if isinstance(event, ContentChunk):
                    text_parts.append(event.content)
                elif isinstance(event, ThinkingChunk):
                    thinking_chars += len(event.content)

        except Exception as e:
            print(f"   ❌ Chat completion task error after {time.monotonic() - start:.0f}s: {e}")
            return ''

        text = "".join(text_parts).strip()
        thinking_note = f", after {thinking_chars} chars of thinking" if thinking_chars else ""
        print(f"   [Brain] Background task done in {time.monotonic() - start:.0f}s "
              f"({len(text)} chars{thinking_note})")
        return text

    def _apply_task_limits(self, payload: Dict[str, Any], answer_tokens: Optional[int]):
        """
        Set max_tokens and thinking on a background task payload from the
        [memory] settings, replacing the conversation's.

        max_tokens is the answer limit plus thinking_budget when thinking is
        on, since reasoning counts toward it; no limit is sent when
        answer_tokens is unset. Thinking itself goes through
        chat_template_kwargs, which is only sent when the payload already has
        it or thinking is wanted, because some servers reject parameters they
        don't know.
        """
        payload.pop("max_tokens", None)
        if answer_tokens:
            payload["max_tokens"] = answer_tokens + (
                config.memory.thinking_budget if config.memory.enable_thinking_mode else 0)

        template_kwargs = dict(payload.get("chat_template_kwargs") or {})
        if config.memory.enable_thinking_mode:
            template_kwargs["enable_thinking"] = True
        elif "enable_thinking" in template_kwargs:
            template_kwargs["enable_thinking"] = False
        if template_kwargs:
            payload["chat_template_kwargs"] = template_kwargs

    def warmup_cache(self, tools=None, test_message: str = "Hello, this is a warmup query to preload the system prompt.") -> bool:
        """
        Send a warmup query to preload the system prompt and enable caching.

        This sends a minimal request with the full system prompt to populate
        the LLM server's prompt cache. Subsequent requests with the same system
        prompt will be faster since the cached prompt can be reused.

        Args:
            tools: Optional list of tools in OpenAI format (MUST match actual query tools for cache alignment)
            test_message: Simple message to send for warmup

        Returns:
            True if warmup was successful, False otherwise
        """
        if not config.network.enable_cache_warming:
            return False

        try:
            print(f"\n🔥 Warming up LLM cache with system prompt...")

            # Create payload for warmup
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": test_message}
                ],
                "max_tokens": 1,  # Minimal response
                "stream": False
            }

            # Add tools if provided (CRITICAL for cache alignment)
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            # Add thinking mode configuration if available
            if config.assistant.enable_thinking_mode:
                payload["chat_template_kwargs"] = {"enable_thinking": True}

            headers = self._build_headers()

            # Send warmup request (no timeout - will wait as long as server is processing)
            response = requests.post(self.api_url, json=payload, headers=headers)

            if response.status_code == 200:
                print("✅ Cache warmup successful - first responses should be faster!")
                return True
            else:
                print(f"⚠️  Cache warmup failed with status {response.status_code}")
                print(response.text)
                return False

        except Exception as e:
            print(f"⚠️  Cache warmup error: {e}")
            return False

class ConversationManager:
    """
    Manager for maintaining conversation history and context.

    This class handles conversation state, message history, and the tool-call
    loop. It is backend-agnostic: history is stored in the neutral
    HistoryMessage shape and the LLMInterface serializes it per API.
    """

    def __init__(self, llm_interface: LLMInterface):
        """
        Initialize conversation manager.

        Args:
            llm_interface: LLM interface to use for queries
        """
        self.llm_interface = llm_interface
        self.conversation_history: List[HistoryMessage] = []

    def build_message(self, role: str, content: str, images: Optional[list] = None,
                      source: Optional[str] = None) -> HistoryMessage:
        """
        Build a history message without adding it.

        Args:
            role: Message role ('user', 'assistant' or 'system')
            content: Message content
            images: Optional list of image dicts for vision queries.
                    Each dict: {"type": "base64", "data": "...", "media_type": "image/jpeg"}
            source: Optional input source tag (e.g. 'VAD', 'TEXT') shown to the model
        """
        if images:
            content_blocks = []
            if content:
                content_blocks.append({"type": "text", "text": content})
            for img in images:
                content_blocks.append({
                    "type": "image",
                    "media_type": img.get("media_type", "image/jpeg"),
                    "data": img["data"],
                })
            return HistoryMessage(role=role, content=content_blocks, source=source)
        return HistoryMessage(role=role, content=content, source=source)

    def add_message(self, role: str, content: str, images: Optional[list] = None, source: Optional[str] = None):
        """Add a message to the conversation history (see build_message for args)."""
        self.conversation_history.append(self.build_message(role, content, images=images, source=source))

    def commit(self, messages: List[HistoryMessage]):
        """Append a finished turn's messages to the history. Engine thread only."""
        self.conversation_history.extend(messages)

    def apply_cut(self, turn_message_ids: List[str], message_id: str, heard_text: str) -> bool:
        """
        Rewrite a committed turn to end where the user stopped perceiving it.

        The message ``message_id`` keeps only ``heard_text`` (which must be a
        prefix of its text) and is marked interrupted. Later assistant text in
        the turn is dropped. Tool calls and results are kept: the tools ran.
        Engine thread only.

        Args:
            turn_message_ids: IDs of the turn's messages
            message_id: Assistant message the cut falls in
            heard_text: Prefix of that message the user perceived

        Returns:
            True if history changed, False if nothing changed or the cut was invalid.
        """
        in_turn = set(turn_message_ids)
        turn = [m for m in self.conversation_history if m.message_id in in_turn]
        cut_index = next((i for i, m in enumerate(turn)
                          if m.message_id == message_id and m.role == "assistant"), None)
        if cut_index is None:
            print(f"   ⚠️  Edit ignored: message {message_id} is not in the turn")
            return False

        target = turn[cut_index]
        full = target.content if isinstance(target.content, str) else target.extract_text()
        if not full.startswith(heard_text):
            # Tolerate trailing whitespace differences (e.g. a UI trimming text)
            if full.startswith(heard_text.rstrip()):
                heard_text = heard_text.rstrip()
            else:
                print(f"   ⚠️  Edit ignored: not a prefix of message {message_id}")
                return False

        changed = False
        if heard_text != full:
            target.content = heard_text
            target.interrupted = True
            changed = True

        dropped = set()
        for msg in turn[cut_index + 1:]:
            if msg.role != "assistant":
                continue
            if msg.tool_calls:
                if msg.content:
                    msg.content = ""
                    changed = True
            else:
                dropped.add(id(msg))
        if dropped:
            self.conversation_history = [m for m in self.conversation_history if id(m) not in dropped]
            changed = True
        return changed

    def run_turn(self, turn: 'TurnState', tool_manager: Optional[ToolManager] = None,
                 streaming: bool = False, cancel_token: Optional['CancelToken'] = None):
        """
        Run one turn's LLM ⇄ tool loop, staging its messages in ``turn``.

        Runs on a turn worker thread. It never touches conversation_history:
        each LLM call sees turn.context() (the history snapshot plus this
        turn so far), and the engine commits the staged messages when the
        turn ends. The opening message is already staged by the caller.

        Yields ResponseEvent objects as the turn progresses:
        - ThinkingChunk / ContentChunk: model output (ContentChunk carries the
          message_id of the HistoryMessage it belongs to)
        - ToolExecuting / ToolResult: around each tool call
        - Continuation: querying the LLM again after tools
        - Complete: the turn finished normally

        Cancellation is checked between events. A cancelled turn returns
        without yielding Complete; closing the LLM generator closes its HTTP
        response. A tool that has started is always allowed to finish.

        Args:
            turn: TurnState to stage messages in
            tool_manager: Optional ToolManager instance for tool execution
            streaming: If True, streams content chunks. If False, yields complete responses.
            cancel_token: Optional CancelToken to stop the loop early
        """
        def cancelled() -> bool:
            return cancel_token is not None and cancel_token.cancelled

        scope = _chat_cancel.set(cancel_token)
        message_id = None
        try:
            tools = None
            if tool_manager and config.tools.enable_tools:
                tools = tool_manager.get_openai_tools()

            # Keep looping until we get a final text response (no more tool calls)
            while not cancelled():
                message_id = new_message_id()
                accumulated_content = ""

                stream = self.llm_interface.query(None, turn.context(), tools, streaming=streaming)
                try:
                    for event in stream:
                        if cancelled():
                            return

                        if isinstance(event, ThinkingChunk):
                            yield event

                        elif isinstance(event, ContentChunk):
                            event.message_id = message_id
                            accumulated_content += event.content
                            turn.stream_text(message_id, event.content)
                            yield event

                        elif isinstance(event, Complete):
                            turn.complete_text(message_id, accumulated_content)
                            yield event
                            return

                        elif isinstance(event, ToolCallsRequested):
                            # Check if we should speak pre-tool dialogue
                            first_tool_name = event.tool_calls[0]['function']['name']
                            should_speak_pre_tool = tool_manager.get_tool_pre_tool_speak(first_tool_name)

                            if event.pre_tool_content:
                                if streaming:
                                    # Streaming: pre-tool chunks were already yielded with is_final=False
                                    # Flush the buffer by sending an empty chunk with is_final=True
                                    # This must happen regardless of should_speak_pre_tool since
                                    # the chunks were already streamed to the console output plugin
                                    # which needs is_final to release its print lock.
                                    yield ContentChunk(content="", is_final=True, message_id=message_id)
                                elif should_speak_pre_tool:
                                    # Non-streaming: pre-tool content wasn't yielded yet, yield it now
                                    yield ContentChunk(content=event.pre_tool_content, is_final=True,
                                                       message_id=message_id)

                                if not should_speak_pre_tool:
                                    print(f"   🎭 Pre-tool dialogue (suppressed): \"{event.pre_tool_content}\"")

                            # Record the pre-tool text even when it isn't spoken: the
                            # pre_tool_speak setting only controls speech, not memory.
                            turn.complete_tool_calls(message_id, event.pre_tool_content, event.tool_calls)

                            finished = yield from self._run_tools(turn, event.tool_calls, tool_manager)
                            if not finished:
                                return

                            # Signal continuation
                            yield Continuation()

                            break  # Exit inner loop, continue outer while loop
                finally:
                    stream.close()

        except Exception as e:
            if cancelled():
                return  # Abandoned worker; nobody is listening
            print(f"   ❌ Query error: {e}")
            import traceback
            traceback.print_exc()
            # Yield as a non-final chunk so the following Complete() event closes
            # the streaming buffer. Marking it is_final=True here would close the
            # buffer prematurely, causing Complete() to emit a second empty message.
            yield ContentChunk(
                content="I'm having trouble processing your request right now.",
                is_final=False,
                message_id=message_id,
            )
            yield Complete()
            return  # Exit generator to prevent infinite retry loop
        finally:
            _chat_cancel.reset(scope)

    def _run_tools(self, turn: 'TurnState', tool_calls: List[Dict], tool_manager: ToolManager):
        """
        Execute a batch of tool calls, staging each result in ``turn``.

        Yields ToolExecuting and ToolResult events. Returns True if every
        call ran and the turn should continue, False if it was cancelled.
        """
        for tool_call in tool_calls:
            function_name = tool_call['function']['name']
            function_args = tool_call['function']['arguments']
            tool_call_id = tool_call.get('id', '')

            # Once claimed, the tool runs to completion even if the turn is
            # cancelled meanwhile: its side effects happen either way, so
            # history must record its real result.
            if not turn.begin_tool(tool_call_id):
                return False

            print(f"   🔧 Tool detected: {function_name}")
            print(f"   📋 Arguments: {function_args}")

            # Notify execution start
            yield ToolExecuting(
                tool_name=function_name,
                tool_args=function_args,
                tool_call_id=tool_call_id,
            )

            # Execute
            tool_result = tool_manager.execute_tool(function_name, function_args)
            print(f"   🔧 Tool result: {tool_result.response}")

            keep_going = turn.end_tool(HistoryMessage(
                role="tool",
                content=tool_result.response if tool_result.success else f"Error: {tool_result.response}",
                tool_call_id=tool_call_id,
            ))

            # Notify execution complete
            yield ToolResult(
                tool_name=function_name,
                result=tool_result.response,
                success=tool_result.success,
                tool_call_id=tool_call_id,
            )

            if not keep_going:
                return False

        return True

    def undo_last_turn(self) -> bool:
        """
        Remove the last conversation turn from history.

        Scans backward to find the last user message and removes everything
        from that point onward.

        Returns:
            True if a turn was removed, False if history was empty.
        """
        if not self.conversation_history:
            return False

        for i in range(len(self.conversation_history) - 1, -1, -1):
            msg = self.conversation_history[i]
            if msg.role == "user":
                del self.conversation_history[i:]
                return True

        return False

    def clear_history(self):
        """Clear the conversation history."""
        self.conversation_history = []

    def get_history_length(self) -> int:
        """Get the number of messages in conversation history."""
        return len(self.conversation_history)
