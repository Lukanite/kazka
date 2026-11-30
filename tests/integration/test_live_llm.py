"""
Opt-in smoke test against a real LLM server.

Skipped unless KAZKA_LIVE_TESTS=1. It uses the network settings and
environment overrides from your assistant_settings.toml (or the file named
by KAZKA_LIVE_CONFIG), so it checks that this machine can reach the
configured LLM. Everything else in the suite uses a scripted fake LLM.

    KAZKA_LIVE_TESTS=1 python -m unittest tests.integration.test_live_llm
"""

import os
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import tests
from tests.support import EngineTestCase, wait_until
from core.config import Config, config
from core.engine import AssistantEngine
from core.plugin_base import InputPlugin, QueuedOutputPlugin

LIVE = os.environ.get("KAZKA_LIVE_TESTS") == "1"
LIVE_CONFIG = os.environ.get("KAZKA_LIVE_CONFIG", os.path.join(tests.REPO_ROOT, "assistant_settings.toml"))

# What the engine says when the LLM request fails (see ConversationManager)
QUERY_ERROR_REPLY = "I'm having trouble processing your request right now."


class _Input(InputPlugin):
    def __init__(self, engine):
        super().__init__(engine, "live_input")

    def start(self):
        pass

    def stop(self):
        pass


class _Collector(QueuedOutputPlugin):
    def __init__(self, engine):
        super().__init__(engine, "live_collector")
        self.texts = []
        self._lock = threading.Lock()

    def start_internal(self):
        pass

    def stop_internal(self):
        pass

    def _process_output(self, text, metadata):
        with self._lock:
            self.texts.append(text)

    def received(self):
        with self._lock:
            return list(self.texts)


@unittest.skipUnless(LIVE, "set KAZKA_LIVE_TESTS=1 to run against the LLM in your settings")
class TestLiveLLM(EngineTestCase):

    def setUp(self):
        if not os.path.exists(LIVE_CONFIG):
            self.skipTest(f"no settings file at {LIVE_CONFIG}")

        # Load your settings with your environment overrides restored
        with patch.dict(os.environ, tests.LIVE_ENV):
            live = Config(LIVE_CONFIG)

        for section in ("network", "assistant"):
            patcher = patch.object(config, section, getattr(live, section))
            patcher.start()
            self.addCleanup(patcher.stop)

        self.engine = AssistantEngine()
        self.input = _Input(self.engine)
        self.output = _Collector(self.engine)
        self.engine.register_input("live_input", self.input)
        self.engine.register_output("live_collector", self.output)
        self.start_engine(self.engine)
        self.output.start()
        self.addCleanup(self.output.stop)

    def test_reply_round_trip(self):
        """A real request reaches the LLM and a reply comes back to the outputs."""
        self.input.emit_input("Reply with one short sentence.", {'source': 'TEXT'})

        self.assertTrue(wait_until(lambda: self.output.received(), timeout=120),
                        "no reply from the LLM within 120s")
        reply = "".join(self.output.received())
        self.assertTrue(reply.strip())
        self.assertNotIn(QUERY_ERROR_REPLY, reply, "the LLM request failed; see the log above")


if __name__ == '__main__':
    unittest.main()
