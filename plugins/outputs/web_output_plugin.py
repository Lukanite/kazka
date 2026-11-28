"""
Web output plugin — broadcasts assistant responses to all connected browser clients.

Extends OutputPlugin directly (not QueuedOutputPlugin) because WebSocket sends
are non-blocking: broadcast() posts a coroutine onto the server's event loop and
returns immediately, so there is no need for a separate worker thread.

Overrides output_chunk() for real-time streaming to clients. Each token is sent
as it arrives, mirroring the console plugin's streaming behaviour.
"""

from typing import Dict, Any

from core.plugin_base import OutputPlugin
from plugins.shared.web_server import WebServer


class WebOutputPlugin(OutputPlugin):
    """
    Output plugin that streams responses to all connected WebSocket clients.

    Receives the shared WebServer instance from WebInputPlugin so both plugins
    use the same server and client registry.
    """

    def __init__(self, engine: 'AssistantEngine', web_server: WebServer):
        super().__init__(engine, "web")
        self._server = web_server
        self._streaming = False  # A reply (or its thinking) is open in clients

    def start(self):
        # Register endpoint so other plugins can push state updates
        # (e.g. voice plugin broadcasts LISTENING / SPEAKING / etc.)
        self.engine.register_endpoint("web", "state_update", self._on_state_update)
        print("✅ Web output plugin started")

    def stop(self):
        print("🛑 Web output plugin stopped")

    # ------------------------------------------------------------------
    # Output interface
    # ------------------------------------------------------------------

    def output_chunk(self, text: str, metadata: Dict[str, Any], is_final: bool = False):
        """
        Stream each token to clients as it arrives.

        Sends a 'chunk' message for every fragment. Clients accumulate the
        tokens and display them inline, closing the bubble on is_final=True.
        """
        is_thinking = metadata.get('is_thinking', False)

        if is_thinking:
            self._streaming = True
            self._server.broadcast({
                "type": "thinking",
                "text": text,
            })
            return

        self._streaming = not is_final
        self._server.broadcast(self._chunk_message(text, is_final, metadata))

        # Keep parent buffer in sync so output() is correct if ever called
        self._chunk_buffer += text
        self._metadata_buffer.update(metadata)
        if is_final:
            self._chunk_buffer = ""
            self._metadata_buffer = {}

    def output(self, text: str, metadata: Dict[str, Any]):
        """
        Non-streaming fallback: send the complete text as a single final chunk.

        Routes thinking content to a 'thinking' message so the web UI renders it
        in a collapsible block rather than as a normal assistant message,
        matching the behaviour of output_chunk() in streaming mode.
        """
        if metadata.get('is_thinking', False):
            self._server.broadcast({
                "type": "thinking",
                "text": text,
            })
            return

        self._server.broadcast(self._chunk_message(text, True, metadata))

    @staticmethod
    def _chunk_message(text: str, is_final: bool, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """A 'chunk' message; carries message_id so the UI can mark where the user stopped reading."""
        message = {
            "type": "chunk",
            "text": text,
            "is_final": is_final,
            "source": metadata.get("source", "UNKNOWN"),
        }
        if metadata.get("message_id"):
            message["message_id"] = metadata["message_id"]
        return message

    def should_handle(self, metadata: Dict[str, Any]) -> bool:
        """Broadcast everything — the web UI is an observer of the whole session."""
        return True

    def on_cancel(self, turn_id: str, metadata: Dict[str, Any]):
        """Tell clients to close the open bubble and mark it interrupted."""
        super().on_cancel(turn_id, metadata)
        if self._streaming:
            # Only when a reply is open; a cancel that just stops TTS on a
            # finished reply has nothing to close here.
            self._streaming = False
            self._server.broadcast({
                "type": "cancelled",
                "turn_id": turn_id,
            })
        return None

    def on_turn_edited(self, turn_id: str, message_id: str, heard_text: str):
        """Show clients where Kazka now believes the user stopped (e.g. a TTS cut)."""
        self._server.record_mark(message_id, heard_text)

    # ------------------------------------------------------------------
    # Tool call rendering
    # ------------------------------------------------------------------

    def tool_call(self, event, metadata: Dict[str, Any]):
        """Forward a ToolExecuting event to clients."""
        self._server.broadcast({
            "type": "tool_call",
            "id": event.tool_call_id,
            "name": event.tool_name,
            "input": event.tool_args,
        })

    def tool_result(self, event, metadata: Dict[str, Any]):
        """Forward a ToolResult event to clients."""
        self._server.broadcast({
            "type": "tool_result",
            "id": event.tool_call_id,
            "name": event.tool_name,
            "result": event.result,
            "success": event.success,
        })

    # ------------------------------------------------------------------
    # State endpoint
    # ------------------------------------------------------------------

    def _on_state_update(self, data: Dict[str, Any]) -> None:
        """
        Receive voice/engine state updates and forward them to clients.

        Registered as the 'web.state_update' endpoint. Follows the same
        calling convention as 'led.set_state': data = {'state': '<STATE>'}.

        Args:
            data: {'state': 'LISTENING'/'PROCESSING_VAD'/'WAITING'/etc.}
        """
        state = data.get("state", "WAITING")
        self._server.broadcast({
            "type": "state",
            "state": state,
        })
