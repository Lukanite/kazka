"""
Base plugin classes for inputs and outputs.

Provides the foundation for all input/output plugins with:
- Thread-safe communication via engine request queue
- QueuedOutputPlugin pattern for sequential processing
- Clean lifecycle management (start/stop)
"""

from abc import ABC, abstractmethod
from collections import deque
from typing import Dict, Any, Optional
from queue import Queue, Empty
import threading


class InputPlugin(ABC):
    """
    Base class for input plugins (voice, button, text, etc.).

    Input plugins produce user input that flows to the engine.
    They run in their own threads and submit input via emit_input().
    """

    def __init__(self, engine: 'AssistantEngine', name: str):
        """
        Initialize input plugin.

        Args:
            engine: Reference to the engine for submitting requests
            name: Plugin name (e.g., "voice", "button", "text")
        """
        self.engine = engine
        self.name = name

    @abstractmethod
    def start(self):
        """
        Start the plugin (called during engine startup).

        Override to:
        - Register endpoints
        - Start background threads
        - Initialize hardware/resources
        """
        pass

    @abstractmethod
    def stop(self):
        """
        Stop the plugin (called during engine shutdown).

        Override to:
        - Stop background threads
        - Release hardware/resources
        - Clean up state
        """
        pass

    def emit_input(self, text: str, metadata: Optional[Dict[str, Any]] = None, images: Optional[list] = None):
        """
        Submit user input to the engine (thread-safe).

        This is the primary way input plugins communicate with the engine.
        Automatically adds plugin name to metadata.

        Args:
            text: User input text
            metadata: Context about the input (source, confidence, etc.)
            images: Optional list of image dicts for vision queries
        """
        if metadata is None:
            metadata = {}

        # Automatically tag input with plugin name
        metadata['plugin'] = self.name

        # Submit to engine queue (thread-safe)
        self.engine.process_input(text, metadata, images)

    def print(self, *args, lock: bool = True, **kwargs):
        """
        Print with optional synchronization to avoid interleaving with streaming output.

        Args:
            *args: Arguments to pass to print()
            lock: If True, acquire print lock (default). Set False for unsynchronized print.
            **kwargs: Keyword arguments to pass to print()
        """
        if lock:
            self.engine.print(*args, **kwargs)
        else:
            print(*args, **kwargs)


class OutputPlugin(ABC):
    """
    Base class for output plugins (TTS, console, LED, etc.).

    Output plugins receive assistant responses and present them to the user.
    They are called by the engine thread when output is broadcast.

    Supports two output modes:
    - output(): Receives complete text (default for non-streaming)
    - output_chunk(): Receives streaming chunks (opt-in for real-time display)

    By default, output_chunk() buffers chunks and calls output() when complete.
    Override output_chunk() to handle streaming chunks immediately.
    """

    def __init__(self, engine: 'AssistantEngine', name: str):
        """
        Initialize output plugin.

        Args:
            engine: Reference to the engine
            name: Plugin name (e.g., "tts", "console", "led")
        """
        self.engine = engine
        self.name = name
        self._chunk_buffer = ""
        self._metadata_buffer: Dict[str, Any] = {}

    @abstractmethod
    def start(self):
        """
        Start the plugin (called during engine startup).

        Override to:
        - Register endpoints
        - Start background threads
        - Initialize hardware/resources
        """
        pass

    @abstractmethod
    def output(self, text: str, metadata: Dict[str, Any]):
        """
        Handle output from the engine.

        Called by the engine thread when output is broadcast.
        For blocking operations (like TTS), use QueuedOutputPlugin instead.

        Args:
            text: Output text or fragment
            metadata: Context about the output (source, fragment_type, etc.)
        """
        pass

    def should_handle(self, metadata: Dict[str, Any]) -> bool:
        """
        Determine if this plugin should handle the output.

        Override to filter based on metadata (e.g., TTS only for voice input).
        Default: handle all output.

        Args:
            metadata: Output metadata

        Returns:
            True if this plugin should process the output
        """
        return True

    def output_chunk(self, text: str, metadata: Dict[str, Any], is_final: bool = False):
        """
        Handle a streaming chunk of output.

        Default behavior: buffer chunks and call output() when is_final=True.
        Override this method to handle chunks immediately (e.g., for real-time
        console streaming).

        Args:
            text: Chunk of output text
            metadata: Output metadata (accumulated via .update())
            is_final: True if this is the last chunk
        """
        self._chunk_buffer += text
        self._metadata_buffer.update(metadata)

        if is_final:
            self.output(self._chunk_buffer, self._metadata_buffer)
            self._chunk_buffer = ""
            self._metadata_buffer = {}

    def on_cancel(self, turn_id: str, metadata: Dict[str, Any]):
        """
        Stop presenting a cancelled turn.

        Called on the engine thread, only if should_handle(metadata) is true
        for the turn. No further chunks of that turn will arrive, so close
        anything left open (e.g. release the console lock, stop speaking).
        It may also arrive for a turn that already finished generating but
        is still being presented.

        Default: discard buffered chunks. Overrides should call super().

        The return value says where the user stopped perceiving the turn
        through this output (see core/turn.py, "Edits"):
        - None: they got everything this plugin was given
        - TurnEdit(message_id, heard_text): they got this far — heard_text is
          a prefix of that message's text (chunks carry metadata['message_id'])
        - EDIT_DEFERRED: not known yet; call engine.report_turn_edit() exactly
          once when it is (e.g. when playback stops). The next input waits
          briefly for it.

        Args:
            turn_id: ID of the cancelled turn (also in metadata['turn_id'])
            metadata: The turn's metadata

        Returns:
            None, a TurnEdit, or EDIT_DEFERRED
        """
        self._chunk_buffer = ""
        self._metadata_buffer = {}
        return None

    def on_turn_edited(self, turn_id: str, message_id: str, heard_text: str):
        """
        A cancelled (or user-marked) turn was rewritten to what the user got.

        Called on the engine thread when an edit is applied: message_id now
        ends after heard_text, and later assistant text in the turn is gone
        from the assistant's memory. Override to show it (e.g. dim the
        unheard part in a UI). Default: no-op.
        """
        pass

    def tool_call(self, event, metadata: Dict[str, Any]):
        """
        Handle a tool-call notification (LLM is about to execute a tool).

        Default: ignore. Override to render tool activity (e.g., web UI).
        """
        pass

    def tool_result(self, event, metadata: Dict[str, Any]):
        """
        Handle a tool-result notification (tool execution finished).

        Default: ignore. Override to render tool output (e.g., web UI).
        """
        pass

    def print(self, *args, lock: bool = True, **kwargs):
        """
        Print with optional synchronization to avoid interleaving with streaming output.

        Args:
            *args: Arguments to pass to print()
            lock: If True, acquire print lock (default). Set False for unsynchronized print.
            **kwargs: Keyword arguments to pass to print()
        """
        if lock:
            self.engine.print(*args, **kwargs)
        else:
            print(*args, **kwargs)

    def lock_console(self):
        """
        Acquire the console print lock for extended streaming output.

        Use when outputting multiple print statements that should not be
        interleaved (e.g., streaming tokens). Must be paired with unlock_console().
        """
        self.engine.acquire_print_lock()

    def unlock_console(self):
        """
        Release the console print lock after streaming output is complete.

        Must be called after lock_console() when streaming is done.
        """
        self.engine.release_print_lock()

    @abstractmethod
    def stop(self):
        """
        Stop the plugin (called during engine shutdown).

        Override to:
        - Stop background threads
        - Release hardware/resources
        - Drain queues
        """
        pass


class QueuedOutputPlugin(OutputPlugin):
    """
    Base class for output plugins that need sequential processing.

    Use this for outputs that:
    - Block for significant time (TTS speaking 1-2s)
    - Must preserve fragment ordering
    - Can't run on the engine thread

    The pattern:
    1. output() queues the fragment (returns immediately)
    2. Worker thread processes queue sequentially
    3. _process_output() can block as long as needed
    """

    def __init__(self, engine: 'AssistantEngine', name: str):
        """
        Initialize queued output plugin.

        Args:
            engine: Reference to the engine
            name: Plugin name
        """
        super().__init__(engine, name)

        # Internal queue for sequential processing
        self.output_queue: Queue = Queue()

        # Worker thread state
        self.worker_thread: Optional[threading.Thread] = None
        self.running = False

        # Recently cancelled turn IDs; queued output for them is skipped
        self._cancelled_turns: deque = deque(maxlen=32)

    def start(self):
        """
        Start the plugin and worker thread.

        Override start_internal() for plugin-specific initialization.
        """
        self.running = True

        # Start worker thread
        self.worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name=f"{self.name}_worker"
        )
        self.worker_thread.start()

        # Call subclass initialization
        self.start_internal()

    @abstractmethod
    def start_internal(self):
        """
        Plugin-specific initialization.

        Override to:
        - Register endpoints
        - Initialize resources
        - Load configuration
        """
        pass

    def output(self, text: str, metadata: Dict[str, Any]):
        """
        Queue output for processing (returns immediately).

        Called by engine thread. Queues the output and returns
        so the engine stays responsive.

        Args:
            text: Output text/fragment
            metadata: Output metadata
        """
        self.output_queue.put({
            'text': text,
            'metadata': metadata
        })

    def _worker_loop(self):
        """
        Worker thread that processes queued output sequentially.

        Internal method - do not override.
        """
        while self.running:
            try:
                # Block waiting for output (with timeout for clean shutdown)
                item = self.output_queue.get(timeout=0.5)

                if item is None:  # Poison pill for shutdown
                    break

                if item['metadata'].get('turn_id') in self._cancelled_turns:
                    continue  # Dequeued just before its turn was cancelled

                # Process output (can block as long as needed)
                self._process_output(item['text'], item['metadata'])

            except Empty:
                # Timeout is normal - just continue loop
                continue

            except Exception as e:
                print(f"❌ {self.name} worker error: {e}")
                import traceback
                traceback.print_exc()

    def on_cancel(self, turn_id: str, metadata: Dict[str, Any]):
        """
        Drop the cancelled turn's queued output and interrupt the current item.

        Subclasses override interrupt_current() to cut off blocking work
        (e.g. audio playback) rather than this method.
        """
        super().on_cancel(turn_id, metadata)
        self._cancelled_turns.append(turn_id)

        # Output is only queued from the engine thread (which is running this),
        # so nothing new arrives while the queue is being filtered.
        kept = []
        while True:
            try:
                item = self.output_queue.get_nowait()
            except Empty:
                break
            if item is None or item['metadata'].get('turn_id') != turn_id:
                kept.append(item)
        for item in kept:
            self.output_queue.put(item)

        self.interrupt_current()
        return None

    def interrupt_current(self):
        """
        Cut short the item _process_output() is working on, if possible.

        Called from the engine thread while the worker may be blocked in
        _process_output(); must be thread-safe. Default: no-op.
        """
        pass

    @abstractmethod
    def _process_output(self, text: str, metadata: Dict[str, Any]):
        """
        Process output fragment (can block).

        Override this to implement the actual output logic.
        This runs in the worker thread and can take as long as needed.

        Args:
            text: Output text/fragment
            metadata: Output metadata
        """
        pass

    def stop(self):
        """
        Stop the plugin and drain queue.

        Sends poison pill and waits for worker thread to finish.
        """
        # Send poison pill to signal shutdown (worker will drain queue first)
        self.output_queue.put(None)

        # Wait for worker to finish processing and exit
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5.0)

            if self.worker_thread.is_alive():
                print(f"⚠️  {self.name} worker thread did not stop cleanly")

        # Now mark as stopped
        self.running = False

        # Call subclass cleanup
        self.stop_internal()

    def stop_internal(self):
        """
        Plugin-specific cleanup.

        Override to release resources, close connections, etc.
        Default: do nothing.
        """
        pass

    def get_queue_size(self) -> int:
        """
        Get current queue size (for testing/monitoring).

        Returns:
            Number of items in queue
        """
        return self.output_queue.qsize()


class ServicePlugin(ABC):
    """
    Base class for service plugins that observe engine state.

    Service plugins receive lifecycle notifications from the engine
    but don't produce input or consume output directly. They react
    to engine events (interactions, startup, shutdown, sleep).
    """

    def __init__(self, engine: 'AssistantEngine', name: str):
        """
        Initialize service plugin.

        Args:
            engine: Reference to the engine
            name: Plugin name (e.g., "sleep_watchdog")
        """
        self.engine = engine
        self.name = name

    @abstractmethod
    def start(self):
        """
        Start the plugin (called during engine startup).

        Override to initialize timers, state, etc.
        """
        pass

    @abstractmethod
    def stop(self):
        """
        Stop the plugin (called during engine shutdown).

        Override to cancel timers, clean up state, etc.
        """
        pass

    def on_interaction_start(self, text: str, metadata: Dict[str, Any], images: Optional[list] = None):
        """
        Called on the engine thread when an interaction begins, before LLM processing.

        Fires for both user-initiated interactions (text/voice/web input) and
        system-initiated ones (e.g. self-wake timers). Inspect
        ``metadata['source']`` to distinguish — wake-fired interactions use
        ``'WAKE_TIMER'``. Implementations that only need the timing signal
        (e.g. pausing idle tracking) can ignore the args.

        Override to react. Default: no-op.
        """
        pass

    def on_interaction_end(self):
        """
        Called on the engine thread after a turn ends (finished, failed or
        cancelled) and its messages are committed to history.

        Override to resume idle tracking. Default: no-op.
        """
        pass

    def on_sleep_start(self):
        """
        Called on the engine thread at the start of a sleep cycle, before
        memories are formed and saved.

        Override to react to sleep beginning, e.g. show a "saving memories"
        indicator that closes when on_session_ready() fires. Default: no-op.
        """
        pass

    def on_session_ready(self):
        """
        Called on the engine thread when a fresh conversation context becomes
        live: once at startup, and after every sleep or reset.

        Override to reset per-session state. Default: no-op.
        """
        pass

    def on_undo(self):
        """
        Called on the engine thread after a turn is successfully undone.

        Override to react to undo events (e.g. sync UI state). Default: no-op.
        """
        pass

    def on_conversation_log_saved(self, log_path: str):
        """
        Called on the engine thread after a conversation log .jsonl file is
        written to disk (during shutdown or sleep cycle).

        Override to react to new log files, e.g. update a search index.
        Default: no-op.
        """
        pass
