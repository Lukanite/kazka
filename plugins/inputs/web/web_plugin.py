"""
Web input plugin — accepts text input from browser clients over WebSocket.

Owns the WebServer lifecycle. Paired with WebOutputPlugin which holds a
reference to the same WebServer instance for broadcasting responses.
"""

from core.plugin_base import InputPlugin
from core.config import config
from plugins.shared.web_server import WebServer


class WebInputPlugin(InputPlugin):
    """
    Input plugin that receives text from browser clients via WebSocket.

    Starts an HTTP/WebSocket server (FastAPI + uvicorn) in a background thread.
    Any connected client can submit text; it is queued through the engine
    just like keyboard input from the text plugin.

    The paired WebOutputPlugin must be given a reference to self.web_server
    so both plugins share the same server instance.
    """

    def __init__(self, engine: 'AssistantEngine'):
        super().__init__(engine, "web")
        self.web_server = WebServer()

    def start(self):
        self.web_server.set_input_callback(self._on_text_received)
        self.web_server.set_edit_callback(self._on_edit_last)
        self.web_server.set_control_callback(self._on_control)
        self.web_server.start(
            host=config.web.host,
            port=config.web.port,
        )
        print(f"✅ Web input plugin started — http://{config.web.host}:{config.web.port}")

    def stop(self):
        self.web_server.stop()
        print("🛑 Web input plugin stopped")

    def _on_text_received(self, text: str, images: list = None, edit: dict = None):
        """
        Called by the WebServer when a client sends a text_input message.

        edit, if given, marks where the user stopped reading the previous
        reply; the engine rewrites that reply to match before this input runs.
        """
        metadata = {"source": "WEB"}
        if edit:
            metadata["edit"] = edit
        self.emit_input(text, metadata, images=images)

    def _on_edit_last(self, text: str, images: list = None):
        """Called by the WebServer when a client edits their last message."""
        # Undo the turn — engine will fire on_undo, which calls undo_last_exchange()
        # to clean up web history and notify all clients.
        self.engine.undo_turn()
        # Submit the edited text as new input
        self.emit_input(text, {"source": "WEB"}, images=images)

    def _on_control(self, action: str):
        """Called by the WebServer when a client sends an engine control action.

        Allowlisted to the safe session controls so a client can't drive
        arbitrary engine internals over the socket.
        """
        if action == "sleep":
            self.engine.sleep()
        elif action == "reset":
            self.engine.reset_conversation()
        elif action == "cancel":
            # Stop button: stop generating and speaking
            self.engine.cancel_turn("web stop button")
        elif action == "undo":
            # Undo the last turn — engine fires on_undo, which broadcasts
            # undo_last to all clients (same path the edit flow uses).
            self.engine.undo_turn()
        else:
            print(f"⚠️  Ignoring unknown web control action: {action!r}")
