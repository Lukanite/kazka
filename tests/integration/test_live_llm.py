"""
Opt-in smoke test against a real LLM server.

Skipped unless KAZKA_LIVE_TESTS=1. It uses the network settings and
environment overrides from your assistant_settings.toml (or the file named
by KAZKA_LIVE_CONFIG), so it checks that this machine can reach the
configured LLM. Everything else in the suite uses a scripted fake LLM.

    KAZKA_LIVE_TESTS=1 python -m unittest tests.integration.test_live_llm

The sleep check runs one memory update on a made-up conversation, in a
temporary folder, so your own memory file is never read or written.
"""

import os
import sys
import tempfile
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


@unittest.skipUnless(LIVE, "set KAZKA_LIVE_TESTS=1 to run against the LLM in your settings")
class TestLiveSleep(unittest.TestCase):
    """One real sleep: the extraction reply parses and recall use is judged."""

    def setUp(self):
        if not os.path.exists(LIVE_CONFIG):
            self.skipTest(f"no settings file at {LIVE_CONFIG}")
        with patch.dict(os.environ, tests.LIVE_ENV):
            live = Config(LIVE_CONFIG)
        for section in ("network", "assistant"):
            patcher = patch.object(config, section, getattr(live, section))
            patcher.start()
            self.addCleanup(patcher.stop)
        prompts = patch.object(config.memory, 'prompts_dir', os.path.join(tests.REPO_ROOT, 'prompts'))
        prompts.start()
        self.addCleanup(prompts.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_sleep_judges_recalled_memories(self):
        from core.llm_interface import HistoryMessage
        from core.memory_manager import Memory, MemoryManager

        manager = MemoryManager(os.path.join(self.tmp.name, "memories.json"))
        manager.backup_dir = None
        manager.log_dir = None
        gym = Memory(id="", content="The user goes to the gym on Tuesdays.", category="preference",
                     timestamp="2026-11-01T10:00:00")
        allergy = Memory(id="", content="The user is allergic to cats.", category="user_fact",
                         timestamp="2026-10-01T10:00:00", archived_at="2026-11-02T02:00:00",
                         archived_reason="over the user_fact limit")
        manager.memories = [gym]
        manager.archived = [allergy]
        recall = [{"id": allergy.id, "line": allergy.content}, {"id": gym.id, "line": gym.content}]
        history = [
            HistoryMessage(role="user", content="My neighbour asked if I could cat-sit this weekend.",
                           timestamp="2026-11-28T14:00:00", recall=recall),
            HistoryMessage(role="assistant", timestamp="2026-11-28T14:00:00",
                           content="Tell them no, unless you fancy a weekend of sneezing and puffy eyes."),
        ]

        seen = {}
        extract = manager._extract_from_conversation_log

        def recording(log):
            result = extract(log)
            seen['result'] = result
            return result

        with patch.object(manager, '_extract_from_conversation_log', recording):
            manager.process_and_save(history)

        self.assertIn('result', seen, "the memory update never ran")
        operations, _, recall_use, recall_codes = seen['result']
        self.assertTrue(recall_use, "the LLM returned no recall_use; see the response above")
        verdicts = {v.get('id'): v.get('use') for v in recall_use if isinstance(v, dict)}
        allergy_code = next(code for code, m in recall_codes.items() if m is allergy)
        self.assertEqual(verdicts.get(allergy_code), "used", f"verdicts: {verdicts}")
        self.assertEqual(allergy.access_count, 1)
        self.assertEqual(gym.access_count, 0, f"verdicts: {verdicts}")


if __name__ == '__main__':
    unittest.main()
