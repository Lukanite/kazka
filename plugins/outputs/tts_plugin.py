"""
TTS Output Plugin - Text-to-speech output with queued processing.

Uses QueuedOutputPlugin to preserve fragment ordering and prevent
the engine thread from blocking on audio playback.
"""

import threading
import time
from typing import Dict, Any, Optional

from core.plugin_base import QueuedOutputPlugin
from core.turn import TurnEdit, EDIT_DEFERRED
from plugins.outputs.tts import TTSManager
from plugins.outputs.tts_formatter import format_for_tts, split_sentences

# Speaking rate used to estimate progress when the TTS engine can't report
# the fraction played (local Piper streams audio of unknown length).
ESTIMATED_CHARS_PER_SECOND = 14.0


class TTSOutputPlugin(QueuedOutputPlugin):
    """
    Text-to-speech output plugin.

    Converts response fragments to speech using TTSManager.
    Uses queued processing so:
    - Engine thread returns immediately (non-blocking)
    - Fragments are spoken in order
    - Long TTS operations don't delay other processing

    Only speaks for voice/button sources by default.

    On cancel, reports how far the user got (see core/turn.py, "Edits"):
    the raw text through the last sentence that was fully spoken.
    """

    def __init__(self, engine: 'AssistantEngine', plugin_config: Dict[str, Any] = None):
        """
        Initialize TTS output plugin.

        Args:
            engine: Reference to the engine
            plugin_config: Optional configuration overrides
        """
        super().__init__(engine, "tts")
        self.plugin_config = plugin_config or {}
        self.tts_manager = None

        # Configure which sources trigger TTS
        self.speak_sources = self.plugin_config.get(
            'speak_sources',
            ['VAD', 'PTT', 'BUTTON', 'WAKE_TIMER']  # Default: voice, button, and scheduled wakes
        )

        # What the worker is speaking: (turn_id, message_id) — guarded by _speak_lock
        self._speak_lock = threading.Lock()
        self._speaking: Optional[tuple] = None
        # Turn whose edit report is owed once the current item stops
        self._report_owed: Optional[str] = None

    def start_internal(self):
        """Initialize TTS manager."""
        print("🔊 Starting TTS output plugin...")

        # Get output device from config if available
        output_device_id = self.plugin_config.get('output_device_id', None)

        # Initialize TTS manager
        self.tts_manager = TTSManager(output_device_id)

        print("✅ TTS output plugin ready")

    def _process_output(self, text: str, metadata: Dict[str, Any]):
        """
        Speak text fragment (runs in worker thread, can block).

        Args:
            text: Response text/fragment to speak
            metadata: Output metadata
        """
        # Format text for TTS (remove action descriptions, formatting, etc.)
        tts_text = format_for_tts(text)

        if not tts_text or not tts_text.strip():
            return  # Skip empty text after formatting

        turn_id = metadata.get('turn_id')
        message_id = metadata.get('message_id')
        with self._speak_lock:
            self._speaking = (turn_id, message_id)
        started = time.monotonic()
        skipped = turn_id in self._cancelled_turns  # Cancelled after the worker dequeued it

        try:
            if not skipped:
                self._speak(tts_text)
        finally:
            with self._speak_lock:
                self._speaking = None
                owed = turn_id is not None and self._report_owed == turn_id
                if owed:
                    self._report_owed = None
            if owed:
                heard = "" if skipped else self._heard_prefix(text, time.monotonic() - started)
                edit = TurnEdit(message_id, heard) if message_id else None
                self.engine.report_turn_edit(turn_id, self.name, edit)

    def _speak(self, tts_text: str):
        """Speak one item, keeping the LED in step."""
        try:
            # Log what we're speaking (truncated for readability)
            display_text = tts_text[:50] + '...' if len(tts_text) > 50 else tts_text
            print(f"   🔊 SPEAKING: \"{display_text}\"")

            # Notify LED we're speaking
            if self.engine.has_endpoint("led", "set_state"):
                self.engine.endpoint_send("led", "set_state", {'state': 'SPEAKING'})

            # Speak the text (blocks until done)
            self.tts_manager.speak(tts_text)

            # Restore LED to waiting state after speaking
            if self.engine.has_endpoint("led", "set_state"):
                self.engine.endpoint_send("led", "set_state", {'state': 'WAITING'})

        except Exception as e:
            print(f"   ❌ TTS error: {e}")
            # Try to restore LED state even on error
            if self.engine.has_endpoint("led", "set_state"):
                self.engine.endpoint_send("led", "set_state", {'state': 'WAITING'})

    def interrupt_current(self):
        """Stop the sentence being spoken right now (queued ones are dropped by the base class)."""
        if self.tts_manager is not None:
            self.tts_manager.interrupt()

    def on_cancel(self, turn_id: str, metadata: Dict[str, Any]):
        """
        Stop speaking the turn and report how far the user got.

        If an item of the turn is being spoken, the report is deferred until
        playback stops. Otherwise the user heard nothing past the first item
        that was waiting (queued, or still buffering while it streams).
        """
        # Mark first, so a worker that already dequeued an item skips it
        self._cancelled_turns.append(turn_id)

        unheard_id = None
        if self._chunk_buffer:
            unheard_id = self._metadata_buffer.get('message_id')
        for item in list(self.output_queue.queue):
            if item is not None and item['metadata'].get('turn_id') == turn_id:
                unheard_id = item['metadata'].get('message_id')
                break

        with self._speak_lock:
            speaking = self._speaking is not None and self._speaking[0] == turn_id
            if speaking:
                self._report_owed = turn_id

        super().on_cancel(turn_id, metadata)

        if speaking:
            return EDIT_DEFERRED
        if unheard_id:
            return TurnEdit(unheard_id, "")
        return None

    def _heard_prefix(self, text: str, elapsed: float) -> str:
        """
        Estimate the raw text the user heard before playback stopped.

        Uses the fraction of audio played when the TTS engine knows it, or a
        typical speaking rate otherwise, and snaps back to the last sentence
        that was fully spoken. Sentences are measured in their spoken (formatted)
        length, so stage directions that aren't spoken don't count.
        """
        manager = self.tts_manager
        if manager is None or getattr(manager, 'last_completed', True):
            return text

        sentences = split_sentences(text)
        spoken_lengths = [len(format_for_tts(sentence)) for sentence in sentences]
        total = sum(spoken_lengths)
        fraction = getattr(manager, 'last_fraction', None)
        spoken = total * fraction if fraction is not None else elapsed * ESTIMATED_CHARS_PER_SECOND

        heard = ""
        covered = 0
        for sentence, length in zip(sentences, spoken_lengths):
            if covered + length > spoken:
                break
            covered += length
            heard += sentence
        return heard

    def should_handle(self, metadata: Dict[str, Any]) -> bool:
        """
        Determine if this output should be spoken.

        Only speaks for configured sources (default: voice/button).
        Text input typically goes to console only.

        Args:
            metadata: Output metadata

        Returns:
            True if TTS should handle this output
        """
        if metadata.get('is_thinking'):
            return False
        source = metadata.get('source', '')
        return source in self.speak_sources

    def stop_internal(self):
        """Cleanup TTS resources."""
        print("🛑 TTS output plugin stopped")
        # TTSManager doesn't need explicit cleanup
        self.tts_manager = None
