"""
Turn execution state, shared between the engine thread and a turn worker.

A turn is one opening message (user input or a system notice) plus
everything the LLM does in reply: streamed text, tool calls, tool results,
continuations. It runs on a dedicated worker thread so the engine thread
stays free to service its queue — including a request to cancel the turn.

Ownership rules:
- The worker never touches the live conversation history. It queries from
  a snapshot taken when the turn starts and stages everything the turn
  produces in a TurnState.
- The engine commits the staged messages to the history in one step when
  the turn ends, so the history is still only mutated on the engine thread.
- Cancelling seals the TurnState: later writes from the worker are ignored.
  A worker blocked on I/O (e.g. waiting for the LLM's first token) is simply
  abandoned; it exits on its own and the engine drops its events.
- A tool that is mid-execution is allowed to finish before the turn seals
  (see TurnState.request_cancel), because its side effects happen whether
  or not history records them.
"""

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.llm_interface import HistoryMessage


# Results recorded for tool calls that a cancellation left without one.
# Every tool call must be answered or the next request is rejected.
TOOL_NOT_RUN_RESULT = "Cancelled: the user interrupted before this tool ran."
TOOL_ABANDONED_RESULT = ("Interrupted: the user cancelled while this tool was still running. "
                         "It may or may not have taken effect.")


def new_id() -> str:
    """Short random identifier for turns and messages."""
    return uuid.uuid4().hex[:12]


class CancelToken:
    """Thread-safe, one-way cancellation flag."""

    def __init__(self):
        self._event = threading.Event()
        self.reason = ""

    def cancel(self, reason: str = ""):
        if not self._event.is_set():
            self.reason = reason
            self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


class TurnState:
    """
    Messages a turn has produced so far.

    Written by the turn worker, sealed and committed by the engine. All
    methods are thread-safe; writes after seal() are silently dropped.
    """

    def __init__(self, turn_id: str, base_history: List[HistoryMessage],
                 opening: Optional[HistoryMessage] = None):
        self.turn_id = turn_id
        self._base = list(base_history)
        self._lock = threading.Lock()
        self._messages: List[HistoryMessage] = [opening] if opening else []
        # Assistant text streamed so far for a message that hasn't completed
        self._partial_id: Optional[str] = None
        self._partial_text = ""
        self._tool_running: Optional[str] = None  # tool_call_id mid-execution
        self._cancel_requested = False
        self._sealed = False

    # ------------------------------------------------------------------
    # Worker side
    # ------------------------------------------------------------------

    def context(self) -> List[HistoryMessage]:
        """History the next LLM call should see: the snapshot plus this turn so far."""
        with self._lock:
            return self._base + self._messages

    def stream_text(self, message_id: str, text: str):
        """Record a streamed text fragment of an assistant message in progress."""
        with self._lock:
            if self._sealed:
                return
            if self._partial_id != message_id:
                self._partial_id = message_id
                self._partial_text = ""
            self._partial_text += text

    def complete_text(self, message_id: str, text: str):
        """Record a finished assistant reply (no tool calls)."""
        with self._lock:
            if self._sealed:
                return
            self._clear_partial()
            if text:
                self._messages.append(HistoryMessage(role="assistant", content=text,
                                                     message_id=message_id))

    def complete_tool_calls(self, message_id: str, pre_tool_content: Optional[str],
                            tool_calls: List[Dict]):
        """Record an assistant message that requests tool calls."""
        with self._lock:
            if self._sealed:
                return
            self._clear_partial()
            # Always keep the pre-tool text so history matches what the model
            # generated (Anthropic continuations can hang or fail otherwise).
            self._messages.append(HistoryMessage(role="assistant", content=pre_tool_content or "",
                                                 tool_calls=tool_calls, message_id=message_id))

    def begin_tool(self, tool_call_id: str) -> bool:
        """Claim permission to run a tool. False once the turn is cancelled."""
        with self._lock:
            if self._sealed or self._cancel_requested:
                return False
            self._tool_running = tool_call_id
            return True

    def end_tool(self, result: HistoryMessage) -> bool:
        """Record a tool result. Returns False if the turn should stop here."""
        with self._lock:
            self._tool_running = None
            if self._sealed:
                return False
            self._messages.append(result)
            return not self._cancel_requested

    # ------------------------------------------------------------------
    # Engine side
    # ------------------------------------------------------------------

    def request_cancel(self) -> bool:
        """
        Stop the turn from starting anything new.

        Returns True if the turn can be sealed right away, or False if a tool
        is mid-execution. In that case the worker ends the turn itself once
        the tool returns.
        """
        with self._lock:
            self._cancel_requested = True
            return self._tool_running is None

    def seal(self) -> List[HistoryMessage]:
        """
        Freeze the turn and return the messages to commit to history.

        Text that was still streaming is kept as an interrupted assistant
        message. Tool calls left without a result get a placeholder result.
        Calling seal() again returns an empty list.
        """
        with self._lock:
            if self._sealed:
                return []
            self._sealed = True

            if self._partial_text:
                self._messages.append(HistoryMessage(role="assistant", content=self._partial_text,
                                                     message_id=self._partial_id, interrupted=True))
            self._clear_partial()

            # Only the last tool-call batch can be unanswered: the turn never
            # continues to the LLM until every call in a batch has a result.
            for i in range(len(self._messages) - 1, -1, -1):
                msg = self._messages[i]
                if msg.role == "assistant" and msg.tool_calls:
                    answered = {m.tool_call_id for m in self._messages[i + 1:] if m.role == "tool"}
                    for tc in msg.tool_calls:
                        tc_id = tc.get('id', '')
                        if tc_id in answered:
                            continue
                        abandoned = tc_id == self._tool_running
                        self._messages.append(HistoryMessage(
                            role="tool",
                            content=TOOL_ABANDONED_RESULT if abandoned else TOOL_NOT_RUN_RESULT,
                            tool_call_id=tc_id,
                        ))
                    break

            return list(self._messages)

    def _clear_partial(self):
        self._partial_id = None
        self._partial_text = ""


@dataclass
class ActiveTurn:
    """Engine-thread bookkeeping for the turn currently running."""
    turn_id: str
    state: TurnState
    metadata: Dict[str, Any]
    streaming: bool
    token: CancelToken = field(default_factory=CancelToken)
    thread: Optional[threading.Thread] = None
    grace_timer: Optional[threading.Timer] = None
