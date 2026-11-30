"""
Tests for LLM token limits and thinking budgets, and for background task
queries (memory extraction, ranking, summaries): tasks always stream, take
thinking and limits from [memory], and turn a failed stream into ''. No
server is needed: the streaming handler is replaced with a scripted one that
records the payload it was given.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests.support  # noqa: F401  (isolates settings before core is imported)
from core.config import Config, config
from core.llm_interface import LLMInterface, ContentChunk, ThinkingChunk, Complete
from core.anthropic_llm_interface import AnthropicLLMInterface


def scripted_stream(*events):
    """A stand-in _handle_streaming_response that records each payload."""
    payloads = []

    def handler(payload):
        payloads.append(payload)
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event

    return handler, payloads


JSON_REPLY = (ThinkingChunk("hmm"), ContentChunk('{"ok": '), ContentChunk('true}'), Complete())

SETTINGS = (
    (config.assistant, 'enable_thinking_mode', False),
    (config.assistant, 'max_chat_tokens', 1024),
    (config.assistant, 'thinking_budget', 4096),
    (config.memory, 'enable_thinking_mode', False),
    (config.memory, 'max_task_tokens', 2048),
    (config.memory, 'thinking_budget', 8192),
    (config.network, 'extra_body', {}),
)


class LimitsTestCase(unittest.TestCase):
    interface = LLMInterface

    def setUp(self):
        self.llm = self.interface(api_url="http://localhost/v1/test", model="test-model",
                                  system_prompt="task")
        for section, name, value in SETTINGS:
            patcher = patch.object(section, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def think(self, section):
        """Patch thinking on for config.assistant or config.memory."""
        patcher = patch.object(section, 'enable_thinking_mode', True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_task(self, *events, max_tokens=None):
        handler, payloads = scripted_stream(*(events or JSON_REPLY))
        with patch.object(self.llm, '_handle_streaming_response', handler):
            result = self.llm.query_chat_for_task("Do the task.", max_tokens=max_tokens)
        return result, payloads[0]


class TestStreamingTask(LimitsTestCase):

    def test_streams_and_returns_only_the_text(self):
        result, payload = self.run_task()
        self.assertEqual(result, '{"ok": true}')
        self.assertIs(payload["stream"], True)
        self.assertEqual(payload["max_tokens"], 2048)

    def test_explicit_max_tokens_wins(self):
        _, payload = self.run_task(max_tokens=300)
        self.assertEqual(payload["max_tokens"], 300)

    def test_unset_task_limit_falls_back_to_the_chat_answer_limit(self):
        self.think(config.assistant)  # The chat's thinking budget must not leak in
        with patch.object(config.memory, 'max_task_tokens', None):
            _, payload = self.run_task()
        self.assertEqual(payload["max_tokens"], 1024)

    def test_stream_failure_returns_empty_even_after_partial_text(self):
        result, _ = self.run_task(ContentChunk('{"ok": '), requests.exceptions.ReadTimeout("silent"))
        self.assertEqual(result, '')


class TestOpenAILimits(LimitsTestCase):

    def test_chat_adds_the_thinking_budget_when_thinking(self):
        self.assertEqual(self.llm._build_query_payload("hi")["max_tokens"], 1024)
        self.think(config.assistant)
        payload = self.llm._build_query_payload("hi")
        self.assertEqual(payload["max_tokens"], 5120)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})

    def test_chat_without_a_limit_sends_none(self):
        self.think(config.assistant)
        with patch.object(config.assistant, 'max_chat_tokens', None):
            self.assertNotIn("max_tokens", self.llm._build_query_payload("hi"))

    def test_task_off_everywhere_sends_no_template_kwargs(self):
        _, payload = self.run_task()
        self.assertNotIn("chat_template_kwargs", payload)

    def test_conversation_thinking_is_switched_off_for_tasks(self):
        self.think(config.assistant)
        _, payload = self.run_task()
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["max_tokens"], 2048)

    def test_task_thinking_adds_its_own_budget(self):
        self.think(config.memory)
        _, payload = self.run_task()
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(payload["max_tokens"], 10240)

    def test_other_template_kwargs_from_extra_body_are_kept(self):
        with patch.object(config.network, 'extra_body', {"chat_template_kwargs": {"foo": 1}}):
            _, payload = self.run_task()
        self.assertEqual(payload["chat_template_kwargs"], {"foo": 1})


class TestAnthropicLimits(LimitsTestCase):
    interface = AnthropicLLMInterface

    def test_chat_budget_goes_on_top_of_the_answer(self):
        payload = self.llm._build_query_payload("hi")
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertNotIn("thinking", payload)

        self.think(config.assistant)
        payload = self.llm._build_query_payload("hi")
        self.assertEqual(payload["thinking"], {"type": "enabled", "budget_tokens": 4096})
        self.assertEqual(payload["max_tokens"], 5120)

    def test_task_thinking_off_is_sent_explicitly(self):
        self.think(config.assistant)
        _, payload = self.run_task()
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(payload["max_tokens"], 2048)

    def test_task_thinking_uses_the_memory_budget(self):
        self.think(config.memory)
        _, payload = self.run_task()
        self.assertEqual(payload["thinking"], {"type": "enabled", "budget_tokens": 8192})
        self.assertEqual(payload["max_tokens"], 10240)


class TestLimitConfig(unittest.TestCase):

    def load(self, toml):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.toml', delete=False, encoding='utf-8') as f:
            f.write(toml)
        self.addCleanup(os.unlink, f.name)
        return Config(config_file=f.name)

    def test_defaults(self):
        cfg = self.load("[memory]\nfile_path = \"m.json\"\n")
        self.assertEqual(cfg.assistant.thinking_budget, 4096)
        self.assertIs(cfg.memory.enable_thinking_mode, False)
        self.assertEqual((cfg.memory.max_task_tokens, cfg.memory.thinking_budget), (2048, 8192))

    def test_old_assistant_task_setting_is_ignored(self):
        cfg = self.load("[assistant]\nmax_task_tokens = 4096\n")
        self.assertEqual(cfg.memory.max_task_tokens, 2048)
        self.assertFalse(hasattr(cfg.assistant, 'max_task_tokens'))

    def test_round_trip(self):
        cfg = self.load("[assistant]\nthinking_budget = 3000\n\n"
                        "[memory]\nenable_thinking_mode = true\nmax_task_tokens = 1500\nthinking_budget = 6000\n")
        again = self.load(cfg._build_toml_string())
        self.assertEqual(again.assistant.thinking_budget, 3000)
        self.assertIs(again.memory.enable_thinking_mode, True)
        self.assertEqual((again.memory.max_task_tokens, again.memory.thinking_budget), (1500, 6000))


if __name__ == '__main__':
    unittest.main()
