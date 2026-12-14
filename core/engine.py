"""
Core Assistant Engine with request queue architecture.

The engine coordinates all components via a thread-safe request queue,
eliminating the need for locks and enabling clean plugin separation.

LLM inference and tool execution run on a per-turn worker thread (see
core/turn.py) so the engine thread stays responsive while a reply is being
generated, and a turn can be cancelled mid-flight.
"""

from collections import deque
from typing import Deque, Dict, Any, Optional, Callable
from queue import Queue, Empty
import threading
import time

from core.requests import (
    EngineRequest,
    ProcessInputRequest,
    EndpointMessageRequest,
    RegisterEndpointRequest,
    BroadcastOutputRequest,
    ShutdownRequest,
    SleepRequest,
    ResetRequest,
    UndoTurnRequest,
    CancelTurnRequest,
    TurnEventRequest,
    TurnFinishedRequest,
    TurnEditRequest,
    EditDeadlineRequest,
)
from core.llm_interface import (
    LLMInterface, ConversationManager,
    ContentChunk, ThinkingChunk, Complete, ToolExecuting, ToolResult,
)
from core.turn import (
    ActiveTurn, TurnState, new_id,
    TurnEdit, TurnRecord, PendingEdits, EDIT_DEFERRED, choose_cut,
)
from core.tool_manager import ToolManager
from core.memory_manager import create_memory_manager
from core.recall import shown_recall_ids
from core.config import config

from core.anthropic_llm_interface import AnthropicLLMInterface


# How long a cancelled turn waits for a tool that is mid-execution before
# committing without its result. Tools are normally quick; this only bounds
# a hung one.
TOOL_CANCEL_GRACE_SECONDS = 10.0

# How long to wait for output plugins to report where the user stopped
# perceiving a cancelled turn (see core/turn.py, "Edits") before the next
# input goes ahead without their report.
EDIT_REPORT_TIMEOUT_SECONDS = 2.0


class AssistantEngine:
    """
    Core orchestrator with fully decoupled request/response architecture.

    Thread Safety:
    - All public methods submit requests to queue (thread-safe)
    - Engine loop processes requests sequentially (single-threaded execution)
    - No locks needed - queue handles synchronization
    - Turns (LLM + tools) run on a worker thread that stages its messages in
      a TurnState; the engine commits them to history when the turn ends.
      Requests that touch the conversation wait for the active turn (see
      EngineRequest.waits_for_turn).
    """

    def __init__(self, engine_config=None):
        """
        Initialize engine with LLM and tool systems.

        Args:
            engine_config: Optional config override (uses global config if None)
        """
        # Core configuration
        self.config = engine_config or config

        # Initialize LLM systems - choose appropriate backend based on config.
        # The conversation manager is shared; only the wire format differs.
        if self.config.network.api_type.lower() == "anthropic":
            print("🤖 Using Anthropic Messages API backend")
            self.llm_interface = AnthropicLLMInterface()
        else:
            print("🤖 Using OpenAI-compatible API backend")
            self.llm_interface = LLMInterface()
        self.conversation_manager = ConversationManager(self.llm_interface)

        self.tool_manager = ToolManager() if self.config.tools.enable_tools else None

        # Memory manager for persistent conversation context
        # ([memory] backend: the JSON file, or the SQLite store)
        self.memory_manager = create_memory_manager(self.config.memory)

        # Per-turn recall ([recall] enabled); set up in _initialize_recall
        self.recall_service = None
        # Ids of the memories injected into the current system prompt
        self._memory_bank_ids: set = set()

        # Endpoint registry (only accessed by engine thread)
        self.endpoints: Dict[str, Dict[str, Callable]] = {}
        # Structure: {"voice": {"wake_requested": callback}}

        # Plugin registries (only accessed by engine thread)
        self.input_plugins: Dict[str, 'InputPlugin'] = {}
        self.output_plugins: Dict[str, 'OutputPlugin'] = {}
        self.service_plugins: Dict[str, 'ServicePlugin'] = {}

        # Request queue (thread-safe - accessed by all threads)
        self.request_queue: Queue[EngineRequest] = Queue()

        # Engine state
        self.running = False
        self.engine_thread: Optional[threading.Thread] = None

        # Turn state (only accessed by engine thread)
        self._turn: Optional[ActiveTurn] = None
        # Requests held back until the active turn ends. Requests that cancel
        # the turn (shutdown, reset, ...) go in the priority lane so they run
        # before inputs that were queued behind the cancelled turn.
        self._deferred: Deque[EngineRequest] = deque()
        self._deferred_priority: Deque[EngineRequest] = deque()
        # The most recent turn, so a cancel can still stop outputs presenting
        # a turn that already finished generating (TTS lag), and edits can
        # rewrite it.
        self._last_turn: Optional[TurnRecord] = None
        # Edits collected for a cancelled turn, applied before the next
        # request that touches history. Inputs wait until every output that
        # deferred its report has reported (or EDIT_REPORT_TIMEOUT_SECONDS).
        self._pending_edits: Optional[PendingEdits] = None

        # Print lock for synchronized console output
        # Used to prevent interleaving when streaming output
        self._print_lock = threading.Lock()

    # =========================================================================
    # Public API (Thread-Safe - Submit Requests to Queue)
    # =========================================================================

    def process_input(self, text: str, metadata: Optional[Dict] = None, images: Optional[list] = None):
        """
        Submit user input for processing (async).
        Thread-safe - can be called from any thread.

        Args:
            text: User input text
            metadata: Context about the input (source, confidence, etc.)
            images: Optional list of image dicts for vision queries
        """
        if metadata is None:
            metadata = {}

        request = ProcessInputRequest(text=text, metadata=metadata, images=images or [])
        self.request_queue.put(request)

    def cancel_turn(self, reason: str = ""):
        """
        Cancel the turn in progress (async).
        Thread-safe - can be called from any thread.

        Stops the LLM, lets a running tool finish, tells output plugins to
        stop presenting the turn, and commits what it produced so far. If no
        turn is generating, outputs are still told to stop presenting the
        last one.

        Args:
            reason: Short description for logs (e.g. "keyboard", "barge-in")
        """
        self.request_queue.put(CancelTurnRequest(reason=reason))

    def report_turn_edit(self, turn_id: str, reporter: str, edit: Optional[TurnEdit]):
        """
        Report where the user stopped perceiving a cancelled turn (async).
        Thread-safe - can be called from any thread.

        For output plugins whose on_cancel() returned EDIT_DEFERRED. Each such
        plugin must call this exactly once per cancel.

        Args:
            turn_id: The cancelled turn
            reporter: The reporting plugin's name
            edit: Where the user stopped, or None if they got everything this
                  plugin was given
        """
        self.request_queue.put(TurnEditRequest(turn_id=turn_id, reporter=reporter, edit=edit))

    def undo_turn(self):
        """
        Undo the last conversation turn (async).
        Thread-safe - can be called from any thread.
        """
        self.request_queue.put(UndoTurnRequest())

    def sleep(self):
        """
        Trigger a sleep cycle: flush memories + reset conversation (async).
        Thread-safe - can be called from any thread.
        """
        self.request_queue.put(SleepRequest())

    def reset_conversation(self):
        """
        Reset the conversation without forming memories (async).
        Discards the current session and reloads last-saved disk state —
        like Ctrl-C + restart, but without quitting.
        Thread-safe - can be called from any thread.
        """
        self.request_queue.put(ResetRequest())

    def endpoint_send(self, target: str, endpoint: str, data: Optional[Dict] = None):
        """
        Send message to component endpoint (async, fire-and-forget).
        Thread-safe - can be called from any thread.

        Args:
            target: Target component name (e.g., "voice")
            endpoint: Endpoint name (e.g., "wake_requested")
            data: Message data
        """
        if data is None:
            data = {}

        request = EndpointMessageRequest(
            target=target,
            endpoint=endpoint,
            data=data
        )
        self.request_queue.put(request)

    def endpoint_call(self, target: str, endpoint: str, data: Optional[Dict] = None,
                     timeout: float = 5.0) -> Optional[Any]:
        """
        Send message to component endpoint and wait for response (sync, blocking).
        Thread-safe - can be called from any thread.

        If called from the engine thread (e.g., inside a service plugin hook),
        dispatches synchronously without queueing — queueing would deadlock,
        since the engine thread is the one that would need to service the queue.

        Args:
            target: Target component name
            endpoint: Endpoint name
            data: Message data
            timeout: Max seconds to wait

        Returns:
            Response from endpoint, or None if timeout/error
        """
        if data is None:
            data = {}

        # Already on the engine thread — dispatch directly to avoid self-deadlock.
        if threading.current_thread() == self.engine_thread:
            return self._dispatch_endpoint_internal(target, endpoint, data)

        # Create response queue for sync request
        response_queue = Queue()

        request = EndpointMessageRequest(
            target=target,
            endpoint=endpoint,
            data=data,
            response_queue=response_queue
        )

        self.request_queue.put(request)

        # Wait for response (blocks caller thread)
        try:
            return response_queue.get(timeout=timeout)
        except Empty:
            print(f"⚠️  Endpoint call timeout: {target}.{endpoint}")
            return None

    def register_endpoint(self, component_name: str, endpoint_name: str, callback: Callable):
        """
        Register a component endpoint (synchronous - blocks until registered).
        Thread-safe - can be called from any thread.

        This is synchronous to eliminate race conditions during startup.
        Ensures endpoints exist before plugins finish start().

        Args:
            component_name: Name of component (e.g., "voice")
            endpoint_name: Endpoint identifier (e.g., "wake_requested")
            callback: Function to call when message arrives
        """
        # Check if we're already on the engine thread
        if threading.current_thread() == self.engine_thread:
            # Already on engine thread - register directly
            self._register_endpoint_internal(component_name, endpoint_name, callback)
        else:
            # Submit request and BLOCK until registered
            response_queue = Queue()
            request = RegisterEndpointRequest(
                component_name=component_name,
                endpoint_name=endpoint_name,
                callback=callback,
                response_queue=response_queue
            )
            self.request_queue.put(request)

            # Block until registration complete
            try:
                response_queue.get(timeout=5.0)
            except Empty:
                print(f"⚠️  Endpoint registration timeout: {component_name}.{endpoint_name}")

    def broadcast_output(self, text: str, metadata: Dict):
        """
        Send output to all output plugins (async).
        Thread-safe - can be called from any thread.

        Args:
            text: Output text
            metadata: Context about the output
        """
        request = BroadcastOutputRequest(text=text, metadata=metadata)
        self.request_queue.put(request)

    def shutdown(self, save_memories: bool = True):
        """
        Request engine shutdown (async).
        Thread-safe - can be called from any thread.

        Args:
            save_memories: Whether to save memories before shutdown
        """
        request = ShutdownRequest(save_memories=save_memories)
        self.request_queue.put(request)

    def has_endpoint(self, target: str, endpoint: str) -> bool:
        """
        Check if endpoint exists (read-only query).
        Thread-safe - dict reads are atomic in CPython.

        Args:
            target: Component name
            endpoint: Endpoint name

        Returns:
            True if endpoint exists
        """
        return (target in self.endpoints and
                endpoint in self.endpoints[target])

    # =========================================================================
    # Engine Loop (Runs in Dedicated Thread)
    # =========================================================================

    def run(self):
        """
        Main engine loop - processes requests from queue.
        Runs in dedicated engine thread.
        """
        print("🎙️  Engine thread started!")
        self.running = True

        # Announce the initial fresh session. Fired here on the engine thread
        # rather than in startup() (which runs on the main thread) so it honors
        # the contract that service hooks fire on the engine thread.
        self._notify_service_plugins("on_session_ready")

        while self.running:
            try:
                # Block waiting for request (with timeout for clean shutdown)
                try:
                    request = self.request_queue.get(timeout=0.1)
                except Empty:
                    # Timeout is normal - just continue loop
                    continue

                # Execute request, then anything it unblocked
                self._execute_request(request)
                self._drain_deferred()

            except Exception as e:
                if self.running:  # Only log if not shutting down
                    print(f"⚠️  Engine loop error: {e}")
                    import traceback
                    traceback.print_exc()

        print("🛑 Engine thread stopped")

    def _execute_request(self, request: EngineRequest):
        """
        Execute a request and handle response if needed.

        Args:
            request: The request to execute
        """
        if request.cancels_turn and (self._turn is not None or self._pending_edits is None):
            # Generation can finish long before playback. Stop presentation
            # before reset/undo discard the record that identifies its output.
            self._cancel_turn_internal(type(request).__name__)
        if request.waits_for_turn and self._turn is not None:
            lane = self._deferred_priority if request.cancels_turn else self._deferred
            lane.append(request)
            return

        if request.waits_for_turn:
            pending = self._pending_edits
            if pending is not None and not pending.ready and not request.cancels_turn:
                # Still waiting for outputs to say where the user stopped
                self._deferred.append(request)
                return
            # History is about to be read or changed: settle the last turn first
            self._resolve_edits(self._take_user_edit(request))

        try:
            # Execute the request
            result = request.execute(self)

            # If this was a sync request, send response
            if request.is_sync():
                request.response_queue.put(result)

        except Exception as e:
            print(f"❌ Request execution error ({type(request).__name__}): {e}")
            import traceback
            traceback.print_exc()

            # Send None for sync requests on error
            if request.is_sync():
                request.response_queue.put(None)

    # =========================================================================
    # Internal Methods (Only Called by Engine Thread via Requests)
    # =========================================================================

    def _register_endpoint_internal(self, component_name: str, endpoint_name: str,
                                   callback: Callable):
        """
        Register endpoint (internal - called by engine thread only).

        Args:
            component_name: Component name
            endpoint_name: Endpoint name
            callback: Callback function
        """
        if component_name not in self.endpoints:
            self.endpoints[component_name] = {}

        self.endpoints[component_name][endpoint_name] = callback
        print(f"   📍 Registered: {component_name}.{endpoint_name}")

    def _dispatch_endpoint_internal(self, target: str, endpoint: str,
                                   data: Dict) -> Any:
        """
        Dispatch message to endpoint (internal - called by engine thread only).

        Args:
            target: Target component name
            endpoint: Endpoint name
            data: Message data

        Returns:
            Result from endpoint callback
        """
        # Check if target component exists
        if target not in self.endpoints:
            print(f"⚠️  Unknown component: {target}")
            return None

        # Check if endpoint exists
        if endpoint not in self.endpoints[target]:
            print(f"⚠️  Unknown endpoint: {target}.{endpoint}")
            return None

        # Call the endpoint
        callback = self.endpoints[target][endpoint]

        try:
            return callback(data)
        except Exception as e:
            print(f"❌ Endpoint error: {target}.{endpoint}: {e}")
            import traceback
            traceback.print_exc()
            return None

    # =========================================================================
    # Turns (engine thread side; the LLM/tool loop runs on a turn worker)
    # =========================================================================

    def _start_turn(self, text: str, metadata: Dict, images: Optional[list] = None,
                    role: str = "user"):
        """
        Start a turn: stage the opening message and hand the LLM ⇄ tool loop
        to a worker thread. Returns immediately.

        The worker posts each ResponseEvent back as a TurnEventRequest (so all
        output still happens on the engine thread) and a TurnFinishedRequest
        when it exits. History is committed in _finish_turn.

        Args:
            text: User input text, or the notification text for system turns
            metadata: Input metadata
            images: Optional list of image dicts for vision queries
            role: "user" for user input, "system" for platform notifications
                  such as a self-wake firing
        """
        turn_id = new_id()[:8]
        metadata = {**metadata, 'turn_id': turn_id}
        streaming = getattr(config.network, 'enable_streaming', False)

        # Notify service plugins that an interaction is starting
        self._notify_service_plugins("on_interaction_start", text, metadata, images)

        try:
            opening = None
            if text or images:
                opening = self.conversation_manager.build_message(
                    role, text, images=images, source=metadata.get('source'))
            state = TurnState(turn_id, self.conversation_manager.conversation_history, opening)
            turn = ActiveTurn(turn_id=turn_id, state=state, metadata=metadata, streaming=streaming)
            if role == "user" and opening is not None and self.recall_service is not None:
                turn.recall_for = opening
            turn.thread = threading.Thread(target=self._turn_worker, args=(turn,),
                                           daemon=True, name=f"Turn-{turn_id}")
            self._turn = turn
            self._last_turn = TurnRecord(turn_id=turn_id, metadata=metadata, broadcast=turn.broadcast)
            turn.thread.start()
        except Exception as e:
            print(f"❌ Failed to start turn: {e}")
            import traceback
            traceback.print_exc()
            self._turn = None
            self._broadcast_output_internal(
                "I'm having trouble processing your request right now.",
                metadata
            )
            self._notify_service_plugins("on_interaction_end")

    def _turn_worker(self, turn: ActiveTurn):
        """Turn worker thread body: run the loop, forward its events to the engine."""
        try:
            if turn.recall_for is not None:
                self._attach_recall(turn)
            for event in self.conversation_manager.run_turn(
                    turn.state, self.tool_manager, streaming=turn.streaming,
                    cancel_token=turn.token):
                self.request_queue.put(TurnEventRequest(turn_id=turn.turn_id, event=event))
        except Exception as e:
            print(f"❌ Turn worker error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.request_queue.put(TurnFinishedRequest(turn_id=turn.turn_id))

    def _attach_recall(self, turn: ActiveTurn):
        """
        Attach recalled memories to the turn's user message (turn worker).

        Runs before the first LLM call, so the [RECALL] note is part of the
        message from the start. A failure only costs the note.
        """
        message = turn.recall_for
        try:
            shown = shown_recall_ids(self.conversation_manager.conversation_history)
            items = self.recall_service.recall(message.extract_text(), shown_ids=shown)
            if items:
                message.recall = items
                print(f"💭 Recalled {len(items)} memories "
                      f"({self.recall_service.last_latency_ms:.0f} ms): "
                      + "; ".join(item['line'] for item in items))
        except Exception as e:
            print(f"⚠️  Recall failed: {e}")

    def _handle_turn_event(self, turn_id: str, event):
        """
        Broadcast one event from a turn worker to output plugins.

        Events from a turn that is no longer active (committed, or abandoned
        after cancel) are dropped. After a cancel, only tool results still go
        out: the tool really ran, so UIs showing the call should see how it
        ended.
        """
        turn = self._turn
        if turn is None or turn.turn_id != turn_id:
            return
        if turn.token.cancelled and not isinstance(event, ToolResult):
            return

        metadata = turn.metadata

        if isinstance(event, ThinkingChunk):
            if not event.content:
                return
            thinking_metadata = {**metadata, 'is_thinking': True}
            if turn.streaming:
                self._broadcast_output_chunk_internal(event.content, thinking_metadata, is_final=False)
            else:
                # Broadcast thinking events unconditionally, plugins decide
                self._broadcast_output_internal(event.content, thinking_metadata)

        elif isinstance(event, ContentChunk):
            if event.content and event.message_id:
                turn.broadcast[event.message_id] = turn.broadcast.get(event.message_id, "") + event.content
            chunk_metadata = {**metadata, 'message_id': event.message_id}
            if turn.streaming:
                self._broadcast_output_chunk_internal(event.content, chunk_metadata, event.is_final)
            elif event.content:
                # Only broadcast ContentChunk events with actual content
                self._broadcast_output_internal(event.content, chunk_metadata)

        elif isinstance(event, ToolExecuting):
            self._broadcast_tool_call_internal(event, metadata)

        elif isinstance(event, ToolResult):
            self._broadcast_tool_result_internal(event, metadata)

        elif isinstance(event, Complete) and turn.streaming:
            # Send empty chunk with is_final=True to close out any streaming buffers
            self._broadcast_output_chunk_internal("", metadata, is_final=True)

    def _finish_turn(self, turn_id: str):
        """
        Seal the active turn and commit its messages to history.

        Called when the worker exits, when a cancel finds no tool running,
        or when a cancelled turn's tool grace period runs out. Stale calls
        for a turn that's already committed are ignored.
        """
        turn = self._turn
        if turn is None or turn.turn_id != turn_id:
            return

        if turn.grace_timer is not None:
            turn.grace_timer.cancel()

        messages = turn.state.seal()
        self.conversation_manager.commit(messages)
        self._turn = None

        record = self._last_turn
        if record is not None and record.turn_id == turn_id:
            record.message_ids = [m.message_id for m in messages]
            record.assistant_ids = [m.message_id for m in messages if m.role == "assistant"]
            record.cancelled = turn.token.cancelled

        if turn.token.cancelled:
            print(f"⏹️  Turn {turn_id} cancelled ({turn.token.reason or 'no reason'}); "
                  f"kept {len(messages)} message(s)")

        # Always close the interaction, even on error or cancel, so service
        # plugins (e.g. the sleep watchdog's idle timer) don't stay paused.
        self._notify_service_plugins("on_interaction_end")

    def _cancel_turn_internal(self, reason: str = "") -> bool:
        """
        Cancel the active turn (engine thread only).

        Stops outputs immediately. The turn is committed right away unless a
        tool is mid-execution; then it is committed when the tool returns, or
        after TOOL_CANCEL_GRACE_SECONDS at the latest.

        Returns:
            True if no turn is active anymore, False if one is still winding down.
        """
        turn = self._turn
        if turn is None:
            # Nothing generating, but outputs may still be presenting the
            # last turn (TTS speaks far slower than the LLM writes).
            if self._last_turn is not None:
                self._notify_outputs_cancel(self._last_turn.turn_id, self._last_turn.metadata)
            return True

        if not turn.token.cancelled:
            turn.token.cancel(reason)
            # Outputs first, so the console closes its open line before we log
            self._notify_outputs_cancel(turn.turn_id, turn.metadata)
            print(f"⏹️  Cancelling turn {turn.turn_id}" + (f" ({reason})" if reason else ""))

        if turn.state.request_cancel():
            self._finish_turn(turn.turn_id)
            return True

        if turn.grace_timer is None:
            print(f"   ⏳ Waiting for a running tool to finish before ending turn {turn.turn_id}")
            timer = threading.Timer(
                TOOL_CANCEL_GRACE_SECONDS,
                lambda: self.request_queue.put(TurnFinishedRequest(turn_id=turn.turn_id)),
            )
            timer.daemon = True
            turn.grace_timer = timer
            timer.start()
        return False

    def _notify_outputs_cancel(self, turn_id: str, metadata: Dict):
        """
        Tell output plugins that handled a turn to stop presenting it, and
        start collecting their edits (where the user stopped perceiving it).
        """
        pending = self._pending_edits
        if pending is None or pending.turn_id != turn_id:
            pending = PendingEdits(turn_id=turn_id)
            self._pending_edits = pending

        for name, plugin in self.output_plugins.items():
            try:
                if not plugin.should_handle(metadata):
                    continue
                result = plugin.on_cancel(turn_id, metadata)
            except Exception as e:
                print(f"⚠️  Error cancelling output {plugin.name}: {e}")
                continue
            if result is EDIT_DEFERRED:
                pending.awaiting.add(name)
            elif isinstance(result, TurnEdit):
                pending.edits.append(TurnEdit(result.message_id, result.heard_text,
                                              result.kind, reporter=name))

        if pending.awaiting and pending.timer is None:
            timer = threading.Timer(
                EDIT_REPORT_TIMEOUT_SECONDS,
                lambda: self.request_queue.put(EditDeadlineRequest(turn_id=turn_id)),
            )
            timer.daemon = True
            pending.timer = timer
            timer.start()

    def _record_turn_edit(self, turn_id: str, reporter: str, edit: Optional[TurnEdit]):
        """Store an edit reported by an output plugin that deferred its report."""
        pending = self._pending_edits
        if pending is None or pending.turn_id != turn_id or reporter not in pending.awaiting:
            return  # Late report (deadline passed, or already resolved)
        pending.awaiting.discard(reporter)
        if isinstance(edit, TurnEdit):
            pending.edits.append(TurnEdit(edit.message_id, edit.heard_text, edit.kind, reporter=reporter))
        if pending.ready and pending.timer is not None:
            pending.timer.cancel()

    def _edit_deadline(self, turn_id: str):
        """Give up waiting for edit reports; the next input proceeds without them."""
        pending = self._pending_edits
        if pending is None or pending.turn_id != turn_id or pending.ready:
            return
        print(f"   ⚠️  No edit report from {', '.join(sorted(pending.awaiting))} "
              f"for turn {turn_id}; continuing without it")
        pending.awaiting.clear()

    def _take_user_edit(self, request: EngineRequest) -> Optional[TurnEdit]:
        """Pull a user-marked edit (e.g. from the web UI) off an input request."""
        if not isinstance(request, ProcessInputRequest):
            return None
        raw = request.metadata.pop('edit', None)
        if (isinstance(raw, dict) and isinstance(raw.get('message_id'), str)
                and isinstance(raw.get('heard_text'), str)):
            return TurnEdit(raw['message_id'], raw['heard_text'], kind="user_marked",
                            reporter=request.metadata.get('plugin', ''))
        return None

    def _resolve_edits(self, user_edit: Optional[TurnEdit] = None):
        """
        Apply the winning edit to the last turn (see core/turn.py, "Edits").

        Runs before any request that reads or changes history, so the
        rewrite always lands before the conversation moves on.
        """
        pending = self._pending_edits
        self._pending_edits = None
        if pending is not None and pending.timer is not None:
            pending.timer.cancel()

        record = self._last_turn
        if record is None or not record.message_ids:
            return
        edits = pending.edits if pending is not None and pending.turn_id == record.turn_id else []
        if not edits and user_edit is None and not record.cancelled:
            return

        cut = choose_cut(record, edits, user_edit)
        # Settled: later requests leave this turn alone (a later cancel of it,
        # e.g. TTS still speaking, can still report new edits).
        record.cancelled = False
        if cut is None:
            return
        if self.conversation_manager.apply_cut(record.message_ids, cut.message_id, cut.heard_text):
            heard = cut.heard_text if len(cut.heard_text) <= 60 else "…" + cut.heard_text[-60:]
            print(f"   ✂️  Turn {record.turn_id} rewritten to what the user got "
                  f"(from {cut.reporter or cut.kind}): \"{heard}\"")
            # The record now describes the rewritten turn
            remaining = {m.message_id for m in self.conversation_manager.conversation_history}
            record.message_ids = [i for i in record.message_ids if i in remaining]
            record.assistant_ids = [i for i in record.assistant_ids if i in remaining]

            for plugin in self.output_plugins.values():
                try:
                    if plugin.should_handle(record.metadata):
                        plugin.on_turn_edited(record.turn_id, cut.message_id, cut.heard_text)
                except Exception as e:
                    print(f"⚠️  Error notifying output {plugin.name} of edit: {e}")

    def _drain_deferred(self):
        """
        Run requests that were held back, until one starts another turn.

        Priority requests (shutdown, reset, ...) only wait for the turn; inputs
        also wait for outputs to report edits for a cancelled turn.
        """
        while self.running and self._turn is None:
            pending = self._pending_edits
            if self._deferred_priority:
                request = self._deferred_priority.popleft()
            elif self._deferred and (pending is None or pending.ready):
                request = self._deferred.popleft()
            else:
                break
            self._execute_request(request)

    def _broadcast_output_internal(self, text: str, metadata: Dict):
        """
        Broadcast to output plugins (internal - called by engine thread only).

        Args:
            text: Output text
            metadata: Output metadata
        """
        for plugin in self.output_plugins.values():
            if plugin.should_handle(metadata):
                plugin.output(text, metadata)

    def _broadcast_output_chunk_internal(self, text: str, metadata: Dict, is_final: bool):
        """
        Broadcast streaming chunk to output plugins (internal - called by engine thread only).

        Args:
            text: Output text chunk
            metadata: Output metadata
            is_final: True if this is the last chunk
        """
        for plugin in self.output_plugins.values():
            if plugin.should_handle(metadata):
                plugin.output_chunk(text, metadata, is_final)

    def _broadcast_tool_call_internal(self, event, metadata: Dict):
        """Broadcast a ToolExecuting event to output plugins."""
        for plugin in self.output_plugins.values():
            if plugin.should_handle(metadata):
                plugin.tool_call(event, metadata)

    def _broadcast_tool_result_internal(self, event, metadata: Dict):
        """Broadcast a ToolResult event to output plugins."""
        for plugin in self.output_plugins.values():
            if plugin.should_handle(metadata):
                plugin.tool_result(event, metadata)

    # =========================================================================
    # Synchronized Print API (Thread-Safe)
    # =========================================================================

    def print(self, *args, **kwargs):
        """
        Thread-safe print that won't interleave with streaming output.

        Use this from plugins instead of built-in print() when the message
        might appear during streaming responses.

        Args:
            *args: Arguments to pass to print()
            **kwargs: Keyword arguments to pass to print()
        """
        with self._print_lock:
            print(*args, **kwargs)

    def acquire_print_lock(self):
        """
        Acquire the print lock for extended streaming output.

        Use this when you need to hold the lock across multiple print calls
        (e.g., streaming chunks). Must be paired with release_print_lock().
        """
        self._print_lock.acquire()

    def release_print_lock(self):
        """
        Release the print lock after streaming output is complete.

        Must be called after acquire_print_lock() when streaming is done.
        """
        self._print_lock.release()

    def _shutdown_internal(self, save_memories: bool):
        """
        Shutdown engine (internal - called by engine thread only).

        Args:
            save_memories: Whether to save memories
        """
        print("🛑 Shutting down engine...")

        # Stop service plugins first (e.g., cancel sleep watchdog timer
        # before memory save to prevent race conditions)
        for plugin in list(self.service_plugins.values()):
            try:
                plugin.stop()
            except Exception as e:
                print(f"⚠️  Error stopping service plugin: {e}")

        if self.memory_manager:
            # Save memories if requested
            if save_memories:
                print("🧠 Processing memories before shutdown...")
                history = self.conversation_manager.conversation_history
                # Save log
                log_path = self.memory_manager.save_conversation_log(history)
                if log_path:
                    self._notify_service_plugins("on_conversation_log_saved", log_path)

                # Form memories
                try:
                    self.memory_manager.process_and_save(history, log_path=log_path)
                    print(f"✅ Memories saved. {config.assistant.name} will remember you next time!")
                except Exception as e:
                    print(f"❌ Error saving memories: {e}")
                    # Continue with shutdown even if memory saving fails
            else:
                print("🧠 Fast shutdown: skipping memory save.")

        # Stop input and output plugins
        for plugin in list(self.input_plugins.values()) + list(self.output_plugins.values()):
            try:
                plugin.stop()
            except Exception as e:
                print(f"⚠️  Error stopping plugin: {e}")

        # Stop engine loop
        self.running = False

    def _sleep_internal(self):
        """
        Perform a sleep cycle: flush memories and reset conversation.

        This is a full cognitive reset — extract memories from the current
        conversation, save them, then start fresh with a clean conversation
        and the updated memory bank injected into the system prompt.

        Called by engine thread only (via SleepRequest).
        """
        print("😴 Sleep cycle starting...")

        # Signal sleep start before the slow memory-formation step, so UIs can
        # show a "saving" state for its duration.
        self._notify_service_plugins("on_sleep_start")

        try:
            # 1. Save conversation log to .jsonl, notify plugins, then process memories
            if self.memory_manager:
                history = self.conversation_manager.conversation_history
                log_path = self.memory_manager.save_conversation_log(history)
                if log_path:
                    self._notify_service_plugins("on_conversation_log_saved", log_path)
                self.memory_manager.process_and_save(history, log_path=log_path)

            # 2. Clear history, rebuild prompt from the now-updated memory bank.
            self._rebuild_fresh_context()

            print("😴 Sleep cycle complete. Conversation reset with fresh memories.")

        except Exception as e:
            print(f"❌ Error during sleep cycle: {e}")
            import traceback
            traceback.print_exc()

    def _reset_internal(self):
        """
        Reset the conversation without forming memories.

        Like Ctrl-C + restart, but without quitting: discard the current
        session (no log saved, no memories formed) and reload the last-saved
        memory bank from disk into a clean conversation.

        Called by engine thread only (via ResetRequest).
        """
        print("🔄 Resetting conversation (discarding current session)...")

        try:
            # Clear history and rebuild prompt from the last-saved memory bank.
            # No save_conversation_log / process_and_save — the session is discarded.
            self._rebuild_fresh_context()

            print("🔄 Conversation reset. Reloaded last-saved memories.")

        except Exception as e:
            print(f"❌ Error during conversation reset: {e}")
            import traceback
            traceback.print_exc()

    def _rebuild_fresh_context(self):
        """
        Clear conversation history and rebuild the system prompt from the
        memory bank on disk. Shared by sleep and reset.

        Caller is responsible for any memory formation/log saving BEFORE
        calling this. Fires on_session_ready once the fresh context is live.
        """
        # Clear conversation history (the LLM message list)
        self.conversation_manager.clear_history()
        self._last_turn = None

        # Reset system prompt to clean base (avoid double-injection)
        resume_history = self.memory_manager.get_resume_history(config.memory.resume_history_count)
        self.llm_interface.system_prompt = config.assistant.get_system_prompt(resume_history=resume_history)

        # Re-initialize memory (loads saved memories, injects into prompt)
        self._initialize_memory()

        # Re-warm LLM cache with new prompt
        self._warmup_llm_cache()

        # Announce that the fresh session is live.
        self._notify_service_plugins("on_session_ready")

    def _undo_turn_internal(self):
        """
        Undo the last conversation turn (internal - called by engine thread only).

        Removes the last user message and all subsequent messages from LLM
        conversation history.
        """
        if not self.conversation_manager.conversation_history:
            print("Nothing to undo.")
            return

        removed = self.conversation_manager.undo_last_turn()
        if not removed:
            print("Nothing to undo.")
            return
        self._last_turn = None

        print("Last turn undone.")
        self._notify_service_plugins("on_undo")

    def _notify_service_plugins(self, event_name: str, *args, **kwargs):
        """
        Notify all service plugins of an event (internal - engine thread only).

        Args:
            event_name: Name of the method to call on each plugin
            *args, **kwargs: Forwarded to each plugin's handler method
        """
        for plugin in self.service_plugins.values():
            try:
                handler = getattr(plugin, event_name, None)
                if handler:
                    handler(*args, **kwargs)
            except Exception as e:
                print(f"⚠️  Error notifying service plugin {plugin.name}.{event_name}: {e}")

    # =========================================================================
    # Plugin Management
    # =========================================================================

    def register_input(self, name: str, plugin: 'InputPlugin'):
        """
        Register input plugin (must be called before startup).

        Args:
            name: Plugin name
            plugin: Plugin instance
        """
        self.input_plugins[name] = plugin
        print(f"✅ Registered input: {name}")

    def register_output(self, name: str, plugin: 'OutputPlugin'):
        """
        Register output plugin (must be called before startup).

        Args:
            name: Plugin name
            plugin: Plugin instance
        """
        self.output_plugins[name] = plugin
        print(f"✅ Registered output: {name}")

    def register_service(self, name: str, plugin: 'ServicePlugin'):
        """
        Register service plugin (must be called before startup).

        Args:
            name: Plugin name
            plugin: Plugin instance
        """
        self.service_plugins[name] = plugin
        print(f"✅ Registered service: {name}")

    def startup(self, plugin_resources: Optional[Dict[str, Any]] = None):
        """
        Initialize all systems and plugins, then start engine thread.

        Args:
            plugin_resources: Resources produced by plugin factories
                (from PluginLoader.get_resources()). Seeded into the tool
                loader so tool factories can request them by name.
        """
        print(f"🚀 Starting {config.assistant.name} Assistant Engine...")

        # Load resume history from previous conversation and set initial system prompt
        resume_history = self.memory_manager.get_resume_history(config.memory.resume_history_count)
        self.llm_interface.system_prompt = config.assistant.get_system_prompt(resume_history=resume_history)

        # Initialize per-turn recall, then the memory system (which feeds it)
        self._initialize_recall()
        self._initialize_memory()

        # Initialize tools if enabled
        # Note: Use 'is not None' because ToolManager.__len__ returns 0 when empty
        if self.tool_manager is not None and self.config.tools.enable_tools:
            self._initialize_tools(plugin_resources or {})

        # Warm up LLM cache with the final system prompt (including memories and tools)
        self._warmup_llm_cache()

        # Start engine thread FIRST so it can process endpoint registrations
        self.engine_thread = threading.Thread(target=self.run, daemon=False, name="EngineThread")
        self.engine_thread.start()

        # Start all plugins (they submit endpoint registrations to queue)
        for name, plugin in self.input_plugins.items():
            print(f"Starting input plugin: {name}")
            plugin.start()

        for name, plugin in self.output_plugins.items():
            print(f"Starting output plugin: {name}")
            plugin.start()

        for name, plugin in self.service_plugins.items():
            print(f"Starting service plugin: {name}")
            plugin.start()

        print("✅ Engine ready!")

        # Wait a moment for endpoint registrations to process
        print(f"📍 Registered endpoints: {self._list_endpoints()}")

    def _list_endpoints(self) -> str:
        """List all registered endpoints for debugging."""
        lines = []
        for component, endpoints in self.endpoints.items():
            for endpoint in endpoints.keys():
                lines.append(f"{component}.{endpoint}")
        return ", ".join(lines) if lines else "none"

    def _initialize_memory(self):
        """Initialize memory system and inject memories into system prompt."""
        print("🧠 Initializing memory system...")

        try:
            # Load existing memories
            self.memory_manager.load_memories()

            # Inject memories into system prompt (always call to resolve {memory_bank} placeholder)
            recent_memories = self.memory_manager.get_recent_context() if self.memory_manager.has_memories() else []
            current_prompt = self.llm_interface.system_prompt
            enhanced_prompt = self.memory_manager.inject_into_prompt(
                current_prompt, recent_memories
            )
            self.llm_interface.system_prompt = enhanced_prompt
            self._memory_bank_ids = {m.id for m in recent_memories}
            self._refresh_recall()

            if recent_memories:
                print(f"   📚 Loaded {self.memory_manager.get_memory_count()} memories")
            else:
                print("   📚 No previous memories found")

        except Exception as e:
            print(f"   ⚠️  Error loading memories: {e}")
            import traceback
            traceback.print_exc()

    def _initialize_recall(self):
        """
        Set up per-turn recall when [recall] enabled is on. It shares the
        embedding model with conversation search ([conversation_search]
        model_path), loaded here so the first turn doesn't stall on it.
        """
        if not self.config.recall.enabled or self.recall_service is not None:
            return
        try:
            from core.embedder import get_embedder
            from core.recall import RecallService
            search = self.config.conversation_search
            embedder = get_embedder(search.model_path, search.tokenizer_path)
            embedder.load()
            # With the SQLite store, vectors live in the database
            store_index = getattr(self.memory_manager, 'vector_index', None)
            self.recall_service = RecallService(
                embedder, self.config.recall.get_index_file(search.index_dir), self.config.recall,
                index=store_index(embedder.model_name) if store_index else None)
            if hasattr(self.memory_manager, 'embedder'):
                self.memory_manager.embedder = embedder
            print("   💭 Per-turn recall enabled")
        except Exception as e:
            print(f"   ⚠️  Recall not available: {e}")
            self.recall_service = None

    def _refresh_recall(self):
        """Re-embed the recallable memories (startup and after each sleep or reset)."""
        if self.recall_service is None:
            return
        try:
            extra = {}
            if hasattr(self.memory_manager, 'recall_graph'):
                # Entities, salience and time spans, from the SQLite store
                extra['graph'] = self.memory_manager.recall_graph()
            self.recall_service.refresh(self.memory_manager.recallable_memories(),
                                        self._memory_bank_ids, **extra)
            print(f"   💭 {self.recall_service.size} memories recallable")
        except Exception as e:
            print(f"   ⚠️  Recall index refresh failed: {e}")

    def _initialize_tools(self, plugin_resources: Dict[str, Any]):
        """Discover and register tools via the tool manifest.

        Hands the entire plugin-provided resource pool to the tool loader.
        The engine doesn't know or care which resources exist by name —
        plugin manifests publish resources, tool manifests consume them.
        """
        print("🔧 Initializing tools...")

        try:
            from core.tool_loader import ToolLoader

            loader = ToolLoader(
                engine=self,
                tool_manager=self.tool_manager,
                config=self.config,
                disabled=set(self.config.tools.disabled_tools or []),
            )

            for name, value in plugin_resources.items():
                loader.add_resource(name, value)
            # The recall tool needs the SQLite store ([memory] backend = "sqlite")
            if getattr(self.memory_manager, 'store', None) is not None:
                from tools.memory_recall import MemoryToolResource
                loader.add_resource("memory_store", MemoryToolResource(
                    self.memory_manager, plugin_resources.get("conversation_index"),
                    lambda: getattr(self.recall_service, 'embedder', None)))

            loader.discover().load_all()
            print(f"✅ {len(self.tool_manager)} tools initialized")

        except Exception as e:
            print(f"⚠️  Error initializing tools: {e}")
            import traceback
            traceback.print_exc()

    def _warmup_llm_cache(self):
        """
        Warm up the LLM cache with the current system prompt.

        This sends a minimal request with the full system prompt to populate
        the LLM server's prompt cache. Subsequent requests with the same system
        prompt will be faster since the cached prompt can be reused.

        IMPORTANT: Includes tool definitions if tools are enabled, to ensure
        cache alignment with actual queries.
        """
        print("🔥 Warming up LLM cache...")

        try:
            # Get tool definitions if tools are enabled
            tools = None
            if self.tool_manager is not None and self.config.tools.enable_tools:
                tools = self.tool_manager.get_openai_tools()
                print(f"   🔧 Including {len(tools)} tools in warmup for cache alignment")

            # The LLM interface already has the final system prompt set
            success = self.llm_interface.warmup_cache(tools=tools)
            if not success:
                print("   ⚠️  Cache warmup failed or disabled - will proceed normally")
            else:
                print("   ✅ LLM cache warmed up")
        except Exception as e:
            print(f"   ⚠️  Cache warmup error: {e}")

    def _wake_internal(self, timer_id: str, delay_description: str, reason: str = "",
                       missed_due_at: str = ""):
        """
        Handle a self-wake timer firing (called by engine thread via WakeRequest).

        Args:
            timer_id: Scheduler's internal timer ID
            delay_description: The human-readable delay that was set
            reason: The assistant's note to itself about why it scheduled the wake
            missed_due_at: When the wake was due, if it fires late because the
                assistant wasn't running then
        """
        from datetime import datetime

        # Include the current time: a wake can fire hours after it was set,
        # and the model has no other sense of how much time has passed.
        now = datetime.now().astimezone()
        notice = (f"schedule_self_wake: The wake you set for '{delay_description}' has fired "
                  f"(ID: {timer_id}). It is now {now:%A %Y-%m-%d %H:%M %Z}.")
        if missed_due_at:
            try:
                due = datetime.fromisoformat(missed_due_at).astimezone()
                notice += (f" It was due {due:%A %Y-%m-%d %H:%M %Z}, while you were not running, "
                           "so it fires late.")
            except ValueError:
                pass
        if reason:
            # The conversation may have been reset (sleep cycle) since scheduling,
            # so the reason is the only reliable record of why this wake exists.
            notice += f" Your reason for scheduling it: {reason}"
        print(f"\n⏰ WAKE-UP TRIGGERED (ID: {timer_id}):")
        print(f"   🔧 Notice: \"{notice}\"")

        wake_metadata = {'source': 'WAKE_TIMER', 'wake_id': timer_id, 'delay_description': delay_description,
                         'reason': reason}

        # Run it as a normal turn opened by a system message: the timer is a
        # platform event, not user input. Sharing the input path gives wakes
        # streaming, tool/thinking events and error handling for free, and
        # service plugins see on_interaction_start/end (source disambiguates).
        self._start_turn(notice, wake_metadata, role="system")

    # =========================================================================
    # Status & Monitoring
    # =========================================================================

    def get_status(self) -> Dict[str, Any]:
        """
        Get engine status for monitoring.

        Returns:
            Status dictionary
        """
        status = {
            'running': self.running,
            'request_queue_size': self.request_queue.qsize(),
            'active_turn': self._turn.turn_id if self._turn else None,
            'deferred_requests': len(self._deferred) + len(self._deferred_priority),
            'input_plugins': list(self.input_plugins.keys()),
            'output_plugins': list(self.output_plugins.keys()),
            'endpoints': self._list_endpoints()
        }
        return status
