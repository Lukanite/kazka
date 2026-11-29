"""
Integration test: Simple input → engine → output flow.

Tests the full pipeline with a scripted fake LLM:
1. Input plugin emits text
2. Engine processes and broadcasts to outputs
3. Output plugin receives and handles

This validates the core architecture works end-to-end. For a check against
a real LLM server, see test_live_llm.py.
"""

import unittest
import threading

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from tests.support import BLOCK, EngineTestCase, use_llm, wait_until
from core.engine import AssistantEngine
from core.llm_interface import Complete, ContentChunk
from core.plugin_base import InputPlugin, QueuedOutputPlugin


class TextInputPlugin(InputPlugin):
    """
    Simple text input plugin for testing.

    Provides a method to simulate user input.
    """

    def __init__(self, engine):
        super().__init__(engine, "text")

    def start(self):
        """Register endpoints for text input."""
        # Register endpoint to receive text programmatically
        self.engine.register_endpoint("text", "submit", self._handle_submit)

    def stop(self):
        """No resources to clean up."""
        pass

    def _handle_submit(self, data):
        """Handle text submission via endpoint."""
        text = data.get('text', '')
        self.emit_input(text, {'source': 'TEXT'})
        return {'status': 'submitted'}

    def submit(self, text: str):
        """Convenience method to submit text directly."""
        self.emit_input(text, {'source': 'TEXT'})


class TestOutputPlugin(QueuedOutputPlugin):
    """
    Test output plugin that captures all output.

    Uses QueuedOutputPlugin to verify ordering is preserved.
    """

    def __init__(self, engine):
        super().__init__(engine, "test_output")
        self.received = []
        self.received_lock = threading.Lock()

    def start_internal(self):
        """No additional initialization needed."""
        pass

    def _process_output(self, text, metadata):
        """Capture output for verification."""
        with self.received_lock:
            self.received.append({
                'text': text,
                'metadata': metadata
            })

    def stop_internal(self):
        """No resources to clean up."""
        pass

    def get_received(self):
        """Thread-safe access to received outputs."""
        with self.received_lock:
            return list(self.received)

    def texts(self):
        return [item['text'] for item in self.get_received()]

    def clear(self):
        """Clear received outputs."""
        with self.received_lock:
            self.received.clear()


class TestSimpleFlow(EngineTestCase):
    """Test the complete input → engine → output flow."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = AssistantEngine()
        self.llm = use_llm(self.engine, reply="Hi there.")

        # Create plugins
        self.text_input = TextInputPlugin(self.engine)
        self.test_output = TestOutputPlugin(self.engine)

        # Register plugins with engine
        self.engine.register_input("text", self.text_input)
        self.engine.register_output("test", self.test_output)

        # Start engine in background thread, then plugins
        self.start_engine(self.engine)
        self.text_input.start()
        self.test_output.start()
        self.addCleanup(self.test_output.stop)

    def test_input_reaches_output(self):
        """Test that input flows through engine to output."""
        self.text_input.submit("Say hi")

        self.assertTrue(wait_until(lambda: self.test_output.get_received()))

        received = self.test_output.get_received()
        self.assertEqual(received[0]['text'], "Hi there.")
        # Metadata should be preserved
        self.assertEqual(received[0]['metadata']['source'], 'TEXT')
        self.assertEqual(received[0]['metadata']['plugin'], 'text')

    def test_multiple_inputs_sequential(self):
        """Test multiple inputs are processed sequentially."""
        self.llm.steps = [[ContentChunk("One."), Complete()], [ContentChunk("Two."), Complete()]]

        self.text_input.submit("Say one")
        self.assertTrue(wait_until(lambda: self.test_output.texts() == ["One."]))

        self.text_input.submit("Say two")
        self.assertTrue(wait_until(lambda: self.test_output.texts() == ["One.", "Two."]))

    def test_endpoint_message_input(self):
        """Test input via endpoint messaging."""
        self.engine.endpoint_send("text", "submit", {'text': "Say hello"})

        self.assertTrue(wait_until(lambda: self.test_output.texts() == ["Hi there."]))

    def test_endpoint_call_returns_response(self):
        """Test synchronous endpoint call returns response."""
        response = self.engine.endpoint_call("text", "submit", {'text': "Say test"})

        # Verify response from endpoint
        self.assertEqual(response['status'], 'submitted')

        # And the input still produces a reply
        self.assertTrue(wait_until(lambda: self.test_output.texts() == ["Hi there."]))

    def test_clean_shutdown(self):
        """Test clean shutdown completes without hanging while a reply is in flight."""
        self.llm.steps = [[ContentChunk("Bye"), BLOCK, Complete()]]
        self.text_input.submit("Say bye")
        self.assertTrue(wait_until(lambda: self.llm.calls == 1))

        # Shutdown should complete cleanly
        self.text_input.stop()
        self.test_output.stop()
        self.engine.shutdown(save_memories=False)
        self.engine.engine_thread.join(timeout=10.0)

        # Verify engine stopped
        self.assertFalse(self.engine.engine_thread.is_alive())
        self.assertFalse(self.engine.running)


class TestMultipleOutputPlugins(EngineTestCase):
    """Test broadcasting to multiple output plugins."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = AssistantEngine()
        use_llm(self.engine, reply="Hello to you both.")

        # Create input
        self.text_input = TextInputPlugin(self.engine)
        self.engine.register_input("text", self.text_input)

        # Create multiple outputs
        self.output1 = TestOutputPlugin(self.engine)
        self.output1.name = "output1"
        self.output2 = TestOutputPlugin(self.engine)
        self.output2.name = "output2"

        self.engine.register_output("output1", self.output1)
        self.engine.register_output("output2", self.output2)

        # Start engine, then plugins
        self.start_engine(self.engine)
        self.text_input.start()
        for output in (self.output1, self.output2):
            output.start()
            self.addCleanup(output.stop)

    def test_broadcast_reaches_all_outputs(self):
        """Test input broadcasts to all registered outputs."""
        self.text_input.submit("Say hello")

        self.assertTrue(wait_until(lambda: self.output1.texts() and self.output2.texts()))

        # Both outputs should receive identical responses
        self.assertEqual(self.output1.texts(), ["Hello to you both."])
        self.assertEqual(self.output2.texts(), ["Hello to you both."])


if __name__ == '__main__':
    unittest.main()
