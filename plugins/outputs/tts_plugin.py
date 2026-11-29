"""
TTS Output Plugin - Text-to-speech output with queued processing.

Uses QueuedOutputPlugin to preserve fragment ordering and prevent
the engine thread from blocking on audio playback.
"""

from dataclasses import dataclass, field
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


@dataclass(eq=False)
class SpeechItem:
    turn_id: str
    message_id: str
    cancelled: threading.Event = field(default_factory=threading.Event)
    started_at: Optional[float] = None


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

        self._speak_lock = threading.Lock()
        # Includes queued, dequeued and synthesizing items until playback ends.
        self._pending_speech: list[SpeechItem] = []

    def start_internal(self):
        """Initialize TTS manager."""
        print("🔊 Starting TTS output plugin...")

        # Get output device from config if available
        output_device_id = self.plugin_config.get('output_device_id', None)

        # Initialize TTS manager
        self.tts_manager = TTSManager(output_device_id)

        print("✅ TTS output plugin ready")

    def output(self, text: str, metadata: Dict[str, Any]):
        if text and metadata.get('turn_id') and metadata.get('message_id'):
            item = SpeechItem(metadata['turn_id'], metadata['message_id'])
            with self._speak_lock:
                self._pending_speech.append(item)
            metadata = {**metadata, '_speech_item': item}
        super().output(text, metadata)

    def _process_output(self, text: str, metadata: Dict[str, Any]):
        item = metadata.get('_speech_item')

        def begin_playback():
            with self._speak_lock:
                if item.cancelled.is_set():
                    return False
                item.started_at = time.monotonic()
                return True

        try:
            tts_text = format_for_tts(text)
            if tts_text.strip():
                if item is None:
                    self._speak(tts_text)
                elif not item.cancelled.is_set():
                    self._speak(tts_text, cancelled=item.cancelled.is_set,
                                begin_playback=begin_playback)
        finally:
            if item is not None:
                with self._speak_lock:
                    if item in self._pending_speech:
                        self._pending_speech.remove(item)
                    report = item.cancelled.is_set() and item.started_at is not None
                if report:
                    heard = self._heard_prefix(text, time.monotonic() - item.started_at)
                    self.engine.report_turn_edit(item.turn_id, self.name, TurnEdit(item.message_id, heard))

    def _speak(self, tts_text: str, **playback):
        """Speak one item, keeping the LED in step."""
        try:
            # Log what we're speaking (truncated for readability)
            display_text = tts_text[:50] + '...' if len(tts_text) > 50 else tts_text
            print(f"   🔊 SPEAKING: \"{display_text}\"")

            # Notify LED we're speaking
            if self.engine.has_endpoint("led", "set_state"):
                self.engine.endpoint_send("led", "set_state", {'state': 'SPEAKING'})

            # Speak the text (blocks until done)
            self.tts_manager.speak(tts_text, **playback)

            # Restore LED to waiting state after speaking
            if self.engine.has_endpoint("led", "set_state"):
                self.engine.endpoint_send("led", "set_state", {'state': 'WAITING'})

        except Exception as e:
            print(f"   ❌ TTS error: {e}")
            # Try to restore LED state even on error
            if self.engine.has_endpoint("led", "set_state"):
                self.engine.endpoint_send("led", "set_state", {'state': 'WAITING'})

    def on_cancel(self, turn_id: str, metadata: Dict[str, Any]):
        """Report an unheard item immediately, even during remote synthesis."""
        with self._speak_lock:
            items = [item for item in self._pending_speech if item.turn_id == turn_id]
            for item in items:
                item.cancelled.set()
            self._pending_speech = [item for item in self._pending_speech if item.turn_id != turn_id]

        result = None
        if items:
            first = items[0]
            result = (EDIT_DEFERRED if first.started_at is not None
                      else TurnEdit(first.message_id, ""))
        elif self._chunk_buffer and self._metadata_buffer.get('turn_id') == turn_id:
            message_id = self._metadata_buffer.get('message_id')
            if message_id:
                result = TurnEdit(message_id, "")
        super().on_cancel(turn_id, metadata)
        return result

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
