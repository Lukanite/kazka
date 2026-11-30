"""
Unit tests for the text input plugin.

Note: These tests don't test actual keyboard input - they test
the plugin's endpoint and programmatic input methods.
"""

import unittest
import threading

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tests.support import EngineTestCase, use_llm, wait_until
from core.engine import AssistantEngine
from core.plugin_base import OutputPlugin
from plugins.inputs.text.text_plugin import TextInputPlugin


class RecordingOutput(OutputPlugin):
    """Collects the replies the engine broadcasts."""

    def __init__(self, engine):
        super().__init__(engine, "recorder")
        self.outputs = []

    def start(self):
        pass

    def stop(self):
        pass

    def output(self, text, metadata):
        self.outputs.append((text, dict(metadata)))


class TestTextPluginBasic(unittest.TestCase):
    """Test text plugin basic functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = AssistantEngine()

    def test_text_plugin_initialization(self):
        """Test text plugin initializes correctly."""
        plugin = TextInputPlugin(self.engine)

        self.assertEqual(plugin.name, "text")
        self.assertFalse(plugin.running)
        self.assertEqual(plugin.quit_key, 'q')
        self.assertEqual(plugin.ptt_key, 'p')
        self.assertEqual(plugin.text_key, 't')

    def test_text_plugin_custom_keys(self):
        """Test text plugin accepts custom key bindings."""
        plugin = TextInputPlugin(self.engine, {
            'quit_key': 'x',
            'ptt_key': 'r',
            'text_key': 'i'
        })

        self.assertEqual(plugin.quit_key, 'x')
        self.assertEqual(plugin.ptt_key, 'r')
        self.assertEqual(plugin.text_key, 'i')


class TestTextPluginSubmit(EngineTestCase):
    """Test text plugin submit functionality."""

    def setUp(self):
        """Set up test fixtures with running engine."""
        self.engine = AssistantEngine()
        self.llm = use_llm(self.engine, reply="Got it.")
        self.output = RecordingOutput(self.engine)
        self.engine.register_output("recorder", self.output)
        self.start_engine(self.engine)

        # Create and start text plugin
        self.text_plugin = TextInputPlugin(self.engine)
        self.text_plugin.start()
        self.addCleanup(self.text_plugin.stop)

    def test_submit_sends_to_engine(self):
        """Test submit() sends input to engine."""
        self.text_plugin.submit("Hello test")

        self.assertTrue(wait_until(lambda: self.output.outputs))
        text, metadata = self.output.outputs[0]
        self.assertEqual(text, "Got it.")
        self.assertEqual(metadata['source'], 'TEXT')

    def test_submit_empty_string_ignored(self):
        """Test that empty strings are ignored."""
        self.text_plugin.submit("")
        self.text_plugin.submit("   ")

        # Inputs are handled in order, so once a real one has been answered
        # the empty ones would have been too
        self.text_plugin.submit("Real input")
        self.assertTrue(wait_until(lambda: self.output.outputs))
        self.assertEqual(self.llm.calls, 1)

    def test_endpoint_submit(self):
        """Test programmatic submit via endpoint."""
        # Call endpoint
        response = self.engine.endpoint_call("text", "submit", {'text': 'Test via endpoint'})

        # Verify response, and that the text reached the LLM
        self.assertEqual(response['status'], 'submitted')
        self.assertTrue(wait_until(lambda: self.output.outputs))


class TestTextPluginShutdown(unittest.TestCase):
    """Test text plugin shutdown callback."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = AssistantEngine()
        self.shutdown_called = False

    def test_shutdown_callback_registration(self):
        """Test that shutdown callback can be registered."""
        plugin = TextInputPlugin(self.engine)

        def on_shutdown():
            self.shutdown_called = True

        plugin.on_shutdown(on_shutdown)

        # Callback should be registered
        self.assertIsNotNone(plugin._shutdown_callback)

    def test_shutdown_callback_called(self):
        """Test that shutdown callback is called when quit key is simulated."""
        plugin = TextInputPlugin(self.engine)

        shutdown_event = threading.Event()

        def on_shutdown():
            shutdown_event.set()

        plugin.on_shutdown(on_shutdown)

        # Simulate callback being triggered
        if plugin._shutdown_callback:
            plugin._shutdown_callback()

        # Verify callback was called
        self.assertTrue(shutdown_event.is_set())


class TestTextPluginLifecycle(EngineTestCase):
    """Test text plugin start/stop lifecycle."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = self.start_engine()

    def test_start_creates_listener_thread(self):
        """Test that start() creates listener thread."""
        plugin = TextInputPlugin(self.engine)
        plugin.start()

        self.assertTrue(plugin.running)
        self.assertIsNotNone(plugin.listener_thread)
        self.assertTrue(plugin.listener_thread.is_alive())

        plugin.stop()

    def test_stop_stops_listener(self):
        """Test that stop() stops the listener."""
        plugin = TextInputPlugin(self.engine)
        plugin.start()
        plugin.stop()

        self.assertFalse(plugin.running)

    def test_endpoint_registered_on_start(self):
        """Test that endpoint is registered on start."""
        plugin = TextInputPlugin(self.engine)
        plugin.start()

        # Endpoint should be registered
        self.assertTrue(plugin._endpoint_registered)
        self.assertTrue(self.engine.has_endpoint("text", "submit"))

        plugin.stop()


if __name__ == '__main__':
    unittest.main()
