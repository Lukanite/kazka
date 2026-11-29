"""
Full system integration tests for the Voice Assistant.

These tests verify end-to-end functionality of the complete system:
- Input → Engine → LLM → Output flow
- Multiple plugin coordination
- Endpoint communication between plugins
- Queue handling under load
- Graceful shutdown

The LLM is a scripted fake, so these run without a server and finish in
seconds. For a check against a real LLM server, see test_live_llm.py.
"""

import unittest
import time
import threading

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from tests.support import BLOCK, EngineTestCase, settle, stop_engine, use_llm, wait_until
from core.engine import AssistantEngine
from core.llm_interface import Complete, ContentChunk
from core.plugin_base import QueuedOutputPlugin
from plugins.inputs.text.text_plugin import TextInputPlugin
from plugins.outputs.console import ConsoleOutputPlugin


class CollectorOutputPlugin(QueuedOutputPlugin):
    """Output plugin that collects all outputs for testing."""

    def __init__(self, engine):
        super().__init__(engine, "collector")
        self.collected = []
        self._lock = threading.Lock()

    def start_internal(self):
        pass

    def _process_output(self, text, metadata):
        with self._lock:
            self.collected.append({
                'text': text,
                'metadata': metadata.copy(),
                'timestamp': time.monotonic()
            })

    def should_handle(self, metadata):
        return True

    def get_collected(self):
        with self._lock:
            return list(self.collected)

    def texts(self):
        return [item['text'] for item in self.get_collected()]

    def clear(self):
        with self._lock:
            self.collected.clear()

    def stop_internal(self):
        pass


class TestFullSystemFlow(EngineTestCase):
    """Test complete system with all components."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = AssistantEngine()
        self.llm = use_llm(self.engine, reply="Hello!")

        # Create plugins
        self.text_input = TextInputPlugin(self.engine)
        self.collector = CollectorOutputPlugin(self.engine)
        self.console = ConsoleOutputPlugin(self.engine, {})

        # Register plugins
        self.engine.register_input("text", self.text_input)
        self.engine.register_output("collector", self.collector)
        self.engine.register_output("console", self.console)

        # Start engine and plugins
        self.start_engine(self.engine)
        for plugin in (self.text_input, self.collector, self.console):
            plugin.start()
            self.addCleanup(plugin.stop)

    def test_text_input_to_llm_response(self):
        """Test text input flows through to LLM and produces output."""
        self.text_input.submit("Say hello in one word")

        self.assertTrue(wait_until(lambda: self.collector.get_collected()))

        # Verify metadata preserved
        collected = self.collector.get_collected()
        self.assertEqual(collected[0]['text'], "Hello!")
        self.assertEqual(collected[0]['metadata']['source'], 'TEXT')
        self.assertEqual(collected[0]['metadata']['plugin'], 'text')

    def test_multiple_sequential_inputs(self):
        """Test multiple inputs are processed in order."""
        self.llm.steps = [[ContentChunk("One."), Complete()], [ContentChunk("Two."), Complete()]]

        self.text_input.submit("Say one")
        self.assertTrue(wait_until(lambda: self.collector.texts() == ["One."]))

        self.text_input.submit("Say two")
        self.assertTrue(wait_until(lambda: self.collector.texts() == ["One.", "Two."]))

    def test_endpoint_communication(self):
        """Test plugins can communicate via endpoints."""
        # Register a test endpoint
        received_messages = []

        def test_handler(data):
            received_messages.append(data)
            return {'status': 'received'}

        self.engine.register_endpoint("test", "message", test_handler)

        # Send message via endpoint
        result = self.engine.endpoint_call("test", "message", {'content': 'hello'})

        # Verify communication worked
        self.assertEqual(result['status'], 'received')
        self.assertEqual(len(received_messages), 1)
        self.assertEqual(received_messages[0]['content'], 'hello')

    def test_broadcast_reaches_all_outputs(self):
        """Test that output broadcasts reach all registered outputs."""
        self.text_input.submit("Say test")

        # Collector should have received output
        self.assertTrue(wait_until(lambda: self.collector.texts() == ["Hello!"]))

    def test_graceful_shutdown_with_pending_input(self):
        """Test graceful shutdown while input is processing."""
        self.llm.steps = [[ContentChunk("Once upon a time"), BLOCK, Complete()]]
        self.text_input.submit("Tell me a short story")

        # Shut down while the LLM is still mid-reply
        self.assertTrue(wait_until(lambda: self.llm.calls == 1))
        self.text_input.stop()
        self.collector.stop()
        self.console.stop()
        self.engine.shutdown(save_memories=False)

        self.engine.engine_thread.join(timeout=10.0)
        self.assertFalse(self.engine.engine_thread.is_alive())


class TestVoicePluginEndpointIntegration(EngineTestCase):
    """Test voice plugin endpoint integration without real audio."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = self.start_engine()

    def test_wake_requested_endpoint_exists(self):
        """Test that voice plugin endpoints can be registered."""
        # Simulate voice plugin registering endpoints
        wake_triggered = []

        def on_wake(data):
            wake_triggered.append(data)

        self.engine.register_endpoint("voice", "wake_requested", on_wake)

        # Send wake request (simulating button press)
        self.engine.endpoint_send("voice", "wake_requested", {'source': 'test'})
        settle(self.engine)

        # Verify handler was called
        self.assertEqual(len(wake_triggered), 1)
        self.assertEqual(wake_triggered[0]['source'], 'test')

    def test_led_state_endpoint(self):
        """Test LED state endpoint communication."""
        state_changes = []

        def on_set_state(data):
            state_changes.append(data.get('state'))

        self.engine.register_endpoint("led", "set_state", on_set_state)

        # Simulate voice plugin sending state changes
        states = ["LISTENING", "PROCESSING_VAD", "WAITING"]
        for state in states:
            self.engine.endpoint_send("led", "set_state", {'state': state})
        settle(self.engine)

        # Verify all states received, in order
        self.assertEqual(state_changes, states)


class TestQueueHandling(EngineTestCase):
    """Test queue handling under various conditions."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = AssistantEngine()
        self.llm = use_llm(self.engine)

        self.text_input = TextInputPlugin(self.engine)
        self.collector = CollectorOutputPlugin(self.engine)

        self.engine.register_input("text", self.text_input)
        self.engine.register_output("collector", self.collector)

        self.start_engine(self.engine)
        for plugin in (self.text_input, self.collector):
            plugin.start()
            self.addCleanup(plugin.stop)

    def test_rapid_inputs_queued(self):
        """Test rapid inputs are queued and processed in order."""
        self.llm.steps = [[ContentChunk(f"Reply {i}."), Complete()] for i in range(3)]

        # Submit multiple inputs rapidly
        for i in range(3):
            self.text_input.submit(f"Say {i}")

        # All inputs should have generated outputs, in order
        self.assertTrue(wait_until(lambda: len(self.collector.get_collected()) >= 3))
        self.assertEqual(self.collector.texts(), ["Reply 0.", "Reply 1.", "Reply 2."])

    def test_output_ordering_preserved(self):
        """Test that output ordering is preserved for a reply in several fragments."""
        self.llm.steps = [[ContentChunk("One. ", is_final=True), ContentChunk("Two. ", is_final=True),
                           ContentChunk("Three."), Complete()]]

        self.text_input.submit("Count from 1 to 3")

        self.assertTrue(wait_until(lambda: "".join(self.collector.texts()) == "One. Two. Three."),
                        f"got {self.collector.texts()}")
        collected = self.collector.get_collected()
        timestamps = [item['timestamp'] for item in collected]
        self.assertEqual(timestamps, sorted(timestamps))


class TestPluginLifecycle(unittest.TestCase):
    """Test plugin lifecycle management."""

    def run_engine(self, engine):
        thread = threading.Thread(target=engine.run, daemon=True, name="TestEngine")
        engine.engine_thread = thread
        self.addCleanup(stop_engine, engine, thread)
        thread.start()
        self.assertTrue(wait_until(lambda: engine.running))

    def test_plugins_start_before_engine(self):
        """
        Test an output plugin can be started before the engine thread.

        Input plugins that register endpoints can't: register_endpoint()
        blocks until the engine handles it (up to 5s), which is why
        engine.startup() starts the engine thread first.
        """
        engine = AssistantEngine()
        use_llm(engine, reply="Hello!")

        # Register plugins first
        text_input = TextInputPlugin(engine)
        collector = CollectorOutputPlugin(engine)

        engine.register_input("text", text_input)
        engine.register_output("collector", collector)

        # Start the collector, then the engine, then the text input
        collector.start()
        self.addCleanup(collector.stop)
        self.run_engine(engine)
        text_input.start()
        self.addCleanup(text_input.stop)

        # Submit input
        text_input.submit("Hello")

        # Should work
        self.assertTrue(wait_until(lambda: collector.texts() == ["Hello!"]))

    def test_plugins_can_stop_independently(self):
        """Test plugins can be stopped while engine runs."""
        engine = AssistantEngine()

        text_input = TextInputPlugin(engine)
        collector = CollectorOutputPlugin(engine)

        engine.register_input("text", text_input)
        engine.register_output("collector", collector)

        self.run_engine(engine)

        text_input.start()
        self.addCleanup(text_input.stop)
        collector.start()

        # Stop collector while engine runs
        collector.stop()
        settle(engine)

        # Engine should still be running
        self.assertTrue(engine.running)


if __name__ == '__main__':
    unittest.main()
