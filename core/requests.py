"""
Request/Response objects for the engine queue system.

All communication with the engine goes through these request objects,
enabling thread-safe operation without locks.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional, Dict, Callable
from queue import Queue
import time
import uuid


@dataclass
class EngineRequest(ABC):
    """
    Base class for all engine requests.

    Each request is a unit of work for the engine to process.
    Requests are submitted to the engine's queue and executed sequentially
    on the engine thread.

    While a turn is running (see core/turn.py), requests that read or change
    the conversation wait for it to end:
    - waits_for_turn: held back until no turn is active, then run in order
    - cancels_turn: also cancels the active turn, and runs ahead of other
      held-back requests once it ends
    Everything else (endpoints, broadcasts, turn events, cancellation) runs
    immediately, which is what keeps the engine responsive mid-turn.
    """
    waits_for_turn: ClassVar[bool] = False
    cancels_turn: ClassVar[bool] = False

    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)

    # For synchronous requests: caller can wait on this queue
    response_queue: Optional[Queue] = None

    @abstractmethod
    def execute(self, engine: 'AssistantEngine') -> Any:
        """
        Execute this request on the engine.

        Args:
            engine: The engine instance to operate on

        Returns:
            Result of the request (will be put in response_queue if sync)
        """
        pass

    def is_sync(self) -> bool:
        """Check if this is a synchronous request (needs response)."""
        return self.response_queue is not None


@dataclass
class ProcessInputRequest(EngineRequest):
    """
    Request to process user input text.

    This triggers the full LLM query pipeline:
    1. Check for special commands (memory, etc.)
    2. Query LLM with tools
    3. Stream response fragments to output plugins
    4. Log conversation to memory
    """
    waits_for_turn: ClassVar[bool] = True

    text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    images: List[Dict[str, Any]] = field(default_factory=list)

    def execute(self, engine: 'AssistantEngine') -> None:
        """Start a turn for this input (runs on a turn worker)."""
        engine._start_turn(self.text, self.metadata, self.images)
        return None  # No return value for input processing


@dataclass
class EndpointMessageRequest(EngineRequest):
    """
    Request to send a message to a component endpoint.

    Enables 1-1 communication between plugins via the endpoint system.
    Example: Button plugin sends "wake_requested" to Voice plugin.
    """
    target: str = ""  # Component name (e.g., "voice")
    endpoint: str = ""  # Endpoint name (e.g., "wake_requested")
    data: Dict[str, Any] = field(default_factory=dict)

    def execute(self, engine: 'AssistantEngine') -> Any:
        """Route message to target endpoint and return result."""
        return engine._dispatch_endpoint_internal(self.target, self.endpoint, self.data)


@dataclass
class RegisterEndpointRequest(EngineRequest):
    """
    Request to register a component endpoint.

    Components register endpoints during startup to expose functionality
    to other components.
    """
    component_name: str = ""
    endpoint_name: str = ""
    callback: Optional[Callable] = None

    def execute(self, engine: 'AssistantEngine') -> None:
        """Register endpoint in engine's registry."""
        engine._register_endpoint_internal(
            self.component_name,
            self.endpoint_name,
            self.callback
        )
        return None


@dataclass
class BroadcastOutputRequest(EngineRequest):
    """
    Request to send output to all output plugins.

    Lets any thread send text straight to output plugins (TTS, console,
    etc.). LLM responses arrive through TurnEventRequest instead.
    """
    text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def execute(self, engine: 'AssistantEngine') -> None:
        """Broadcast to all output plugins."""
        engine._broadcast_output_internal(self.text, self.metadata)
        return None


@dataclass
class ShutdownRequest(EngineRequest):
    """
    Request to shutdown the engine.

    Triggers graceful shutdown:
    1. Stop accepting new requests
    2. Stop all plugins
    3. Save memories (if requested)
    4. Exit engine loop
    """
    waits_for_turn: ClassVar[bool] = True
    cancels_turn: ClassVar[bool] = True

    save_memories: bool = True

    def execute(self, engine: 'AssistantEngine') -> None:
        """Initiate shutdown sequence."""
        engine._shutdown_internal(self.save_memories)
        return None


@dataclass
class SleepRequest(EngineRequest):
    """
    Request to perform a sleep cycle (memory flush + conversation reset).

    Triggers:
    1. Extract and save memories from conversation log
    2. Clear conversation history
    3. Rebuild system prompt with fresh memories
    """
    waits_for_turn: ClassVar[bool] = True
    cancels_turn: ClassVar[bool] = True

    def execute(self, engine: 'AssistantEngine') -> None:
        """Perform sleep cycle."""
        engine._sleep_internal()
        return None


@dataclass
class ResetRequest(EngineRequest):
    """
    Request to reset the conversation without forming memories.

    Like Ctrl-C + restart, but without quitting the process:
    1. Clear conversation history (current session is discarded)
    2. Rebuild system prompt from last-saved memory bank on disk

    Unlike SleepRequest, this does NOT save a conversation log or form
    new memories — the current session is thrown away.
    """
    waits_for_turn: ClassVar[bool] = True
    cancels_turn: ClassVar[bool] = True

    def execute(self, engine: 'AssistantEngine') -> None:
        """Perform conversation reset."""
        engine._reset_internal()
        return None


@dataclass
class UndoTurnRequest(EngineRequest):
    """
    Request to undo the last conversation turn.

    Removes the last user message and all subsequent assistant/tool messages
    from conversation history, and removes the corresponding entry from
    the memory manager's conversation log.
    """
    waits_for_turn: ClassVar[bool] = True
    cancels_turn: ClassVar[bool] = True

    def execute(self, engine: 'AssistantEngine') -> None:
        """Undo the last conversation turn."""
        engine._undo_turn_internal()
        return None


@dataclass
class WakeRequest(EngineRequest):
    """
    Request to handle a self-wake timer firing.

    Injects a tool message into conversation and queries the LLM,
    allowing the assistant to re-engage in conversation after a scheduled delay.
    Waits for any active turn to finish, so wakes never interleave with a reply.
    """
    waits_for_turn: ClassVar[bool] = True

    timer_id: str = ""
    delay_description: str = ""
    reason: str = ""
    # ISO time the wake was due, set when it fires late because Kazka
    # wasn't running then (a timer restored after a restart)
    missed_due_at: str = ""

    def execute(self, engine: 'AssistantEngine') -> None:
        """Handle wake-up on the engine thread."""
        engine._wake_internal(self.timer_id, self.delay_description, self.reason,
                              missed_due_at=self.missed_due_at)
        return None


@dataclass
class CancelTurnRequest(EngineRequest):
    """
    Request to cancel the active turn (e.g. barge-in, a stop key).

    Stops the turn worker, tells output plugins to stop presenting it, and
    commits whatever the turn produced so far. With no turn active, outputs
    are still told to stop presenting the last turn (TTS may still be
    speaking a reply that finished generating long ago).
    """
    reason: str = ""

    def execute(self, engine: 'AssistantEngine') -> None:
        engine._cancel_turn_internal(self.reason)
        return None


@dataclass
class TurnEventRequest(EngineRequest):
    """A ResponseEvent from a turn worker, to broadcast on the engine thread."""
    turn_id: str = ""
    event: Any = None

    def execute(self, engine: 'AssistantEngine') -> None:
        engine._handle_turn_event(self.turn_id, self.event)
        return None


@dataclass
class TurnFinishedRequest(EngineRequest):
    """
    A turn worker has exited, or a cancelled turn's grace period ran out.

    Seals the turn and commits its messages. Ignored if the turn has
    already been committed (e.g. a worker abandoned on cancel exits later).
    """
    turn_id: str = ""

    def execute(self, engine: 'AssistantEngine') -> None:
        engine._finish_turn(self.turn_id)
        return None


@dataclass
class TurnEditRequest(EngineRequest):
    """An output plugin reporting where the user stopped perceiving a cancelled turn."""
    turn_id: str = ""
    reporter: str = ""
    edit: Any = None  # Optional[TurnEdit]; None means "presented everything it got"

    def execute(self, engine: 'AssistantEngine') -> None:
        engine._record_turn_edit(self.turn_id, self.reporter, self.edit)
        return None


@dataclass
class EditDeadlineRequest(EngineRequest):
    """Stop waiting for output plugins to report edits for a cancelled turn."""
    turn_id: str = ""

    def execute(self, engine: 'AssistantEngine') -> None:
        engine._edit_deadline(self.turn_id)
        return None
