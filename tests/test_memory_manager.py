"""
Tests for memory reconciliation during sleep: the extractor's add / update /
merge / retire operations, archiving instead of deleting, and source
timestamps. Uses a scripted fake LLM, so no server is needed.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests.support  # noqa: F401  (isolates settings before core is imported)
from core.config import config
from core.llm_interface import HistoryMessage
import core.memory_manager as memory_module
from core.memory_manager import Memory, MemoryManager

PROMPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'prompts'))
LOG_PATH = os.path.join("log", "conversation_20261128_020000.jsonl")


class ScriptedLLM:
    """Returns the scripted responses in order and records each prompt."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def query_chat_for_task(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def ops(*operations):
    return json.dumps({"operations": list(operations)})


def history(*exchanges):
    """
    HistoryMessages for (user_text, reply, timestamp) exchanges. A fourth
    item lists the memories recalled for that exchange.
    """
    messages = []
    for user_text, reply, timestamp, *recalled in exchanges:
        recall = [{"id": m.id, "line": m.content} for m in recalled[0]] if recalled else None
        messages.append(HistoryMessage(role="user", content=user_text, timestamp=timestamp, recall=recall))
        messages.append(HistoryMessage(role="assistant", content=reply, timestamp=timestamp))
    return messages


def recall_ops(*verdicts, operations=()):
    return json.dumps({"operations": list(operations),
                       "recall_use": [{"id": code, "use": use} for code, use in verdicts]})


def fact(content, category="user_fact", timestamp="2026-11-01T10:00:00", **extra):
    return Memory(id="", content=content, category=category, timestamp=timestamp, **extra)


TWO_EXCHANGES = history(
    ("Morning!", "Morning.", "2026-11-28T09:00:00"),
    ("I started at the hospital today.", "Congratulations!", "2026-11-28T18:30:00"),
)


class MemoryTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with patch.object(config.memory, 'prompts_dir', PROMPTS_DIR), \
                patch.object(memory_module, 'LLMInterface', Mock()), \
                patch.object(memory_module, 'AnthropicLLMInterface', Mock()):
            self.manager = MemoryManager(os.path.join(self.tmp.name, "memories.json"))
        self.manager.backup_dir = None
        self.manager.log_dir = None

    def run_sleep(self, *responses, conversation=TWO_EXCHANGES, log_path=LOG_PATH):
        self.manager.llm = ScriptedLLM(*responses)
        self.manager.process_and_save(conversation, log_path=log_path)
        return self.manager.llm

    def active(self, content):
        return next(m for m in self.manager.memories if m.content == content)

    def contents(self, memories):
        return sorted(m.content for m in memories)


class TestOperations(MemoryTestCase):

    def test_update_supersedes_and_records_the_source_exchange(self):
        old = fact("The user works at a bakery.", access_count=4, importance_score=0.7)
        self.manager.memories = [old]

        self.run_sleep(
            ops({"op": "update", "id": "m1", "content": "The user works at the hospital.", "exchange": "e2"}),
            "• Started a new job.",
        )

        new = self.active("The user works at the hospital.")
        self.assertEqual(new.timestamp, "2026-11-28T18:30:00")
        self.assertEqual(new.source, "conversation_20261128_020000.jsonl:1")
        self.assertEqual((new.access_count, new.importance_score), (4, 0.7))
        self.assertEqual(self.manager.archived, [old])
        self.assertEqual((old.archived_reason, old.superseded_by), ("updated", new.id))
        self.assertIsNotNone(old.archived_at)
        self.assertNotIn(old, self.manager.memories)

    def test_merge_and_retire(self):
        a = fact("The user likes tea.", "preference", "2026-10-01T08:00:00", access_count=1)
        b = fact("The user drinks green tea daily.", "preference", "2026-11-02T08:00:00", access_count=2)
        project = fact("The user is renovating the kitchen.", "project")
        self.manager.memories = [a, b, project]

        self.run_sleep(
            ops({"op": "merge", "ids": ["m1", "m2"], "content": "The user drinks green tea every day."},
                {"op": "retire", "id": "m3", "reason": "The kitchen is finished."}),
            "• Chatted about tea.",
        )

        merged = self.active("The user drinks green tea every day.")
        self.assertEqual(merged.category, "preference")
        self.assertEqual(merged.timestamp, "2026-11-02T08:00:00")  # newest of the merged memories
        self.assertEqual(merged.access_count, 3)
        self.assertEqual({m.superseded_by for m in (a, b)}, {merged.id})
        self.assertEqual(project.archived_reason, "retired: The kitchen is finished.")
        self.assertIsNone(project.superseded_by)
        self.assertEqual(self.contents(self.manager.archived), self.contents([a, b, project]))

    def test_add_uses_the_exchange_time_and_summary_uses_the_last_exchange(self):
        self.run_sleep(
            ops({"op": "add", "content": "The user started a hospital job.", "category": "event", "exchange": "e2"}),
            "• Started a new job.",
        )

        added = self.active("The user started a hospital job.")
        self.assertEqual((added.timestamp, added.source),
                         ("2026-11-28T18:30:00", "conversation_20261128_020000.jsonl:1"))
        summary = self.active("• Started a new job.")
        self.assertEqual((summary.category, summary.timestamp, summary.source),
                         ("conversation", "2026-11-28T18:30:00", "conversation_20261128_020000.jsonl"))

    def test_invalid_operations_are_skipped(self):
        keep = fact("The user has a dog named Biscuit.")
        summary = fact("• Talked about dogs.", "conversation")
        self.manager.memories = [keep, summary]

        self.run_sleep(
            ops({"op": "retire", "id": "m1", "reason": "test"},
                {"op": "update", "id": "m1", "content": "reused code"},
                {"op": "retire", "id": "m2"},                        # summaries get no code
                {"op": "merge", "ids": ["m1", "m1"], "content": "repeated"},
                {"op": "add", "content": "bad category", "category": "conversation"},
                {"op": "add", "content": "", "category": "user_fact"},
                {"op": "update", "id": ["m1"], "content": "unhashable id"},
                {"op": "forget", "id": "m1"},
                "not an object"),
            "• Short chat.",
        )

        self.assertEqual(self.manager.archived, [keep])
        self.assertEqual(self.contents(self.manager.memories),
                         ["• Short chat.", "• Talked about dogs."])

    def test_missing_exchange_falls_back_to_now_without_a_source(self):
        self.run_sleep(
            ops({"op": "add", "content": "The user is left-handed.", "category": "user_fact", "exchange": "e99"}),
            "• Chat.",
        )
        added = self.active("The user is left-handed.")
        self.assertIsNone(added.source)
        self.assertGreater(added.timestamp, "2026-11-28T18:30:00")

    def test_older_add_only_format_still_adds(self):
        self.run_sleep(
            json.dumps({"extracted": [{"content": "The user's name is Sam.", "category": "user_fact"}]}),
            "• Introductions.",
        )
        self.assertEqual(self.active("The user's name is Sam.").category, "user_fact")

    def test_unparseable_response_changes_nothing_but_still_summarizes(self):
        keep = fact("The user has a dog named Biscuit.")
        self.manager.memories = [keep]

        self.run_sleep("I couldn't decide, sorry.", "• Chat.")

        self.assertEqual(self.contents(self.manager.memories), ["The user has a dog named Biscuit.", "• Chat."])
        self.assertEqual(self.manager.archived, [])

    def test_prompt_shows_fact_codes_and_numbered_exchanges(self):
        self.manager.memories = [fact("The user has a dog named Biscuit."), fact("• Old chat.", "conversation")]

        llm = self.run_sleep(ops(), "• Chat.")

        prompt = llm.prompts[0]
        self.assertIn("m1 [user_fact, ", prompt)
        self.assertNotIn("Old chat", prompt)
        self.assertIn("[e2] (Sat 2026-11-28 18:30)\nUser: I started at the hospital today.", prompt)
        self.assertNotIn("{assistant_name}", prompt)

    def test_exchange_references(self):
        index = MemoryManager._exchange_index
        self.assertEqual([index(r, 3) for r in ("e1", "E3", " e2 ", 2, "3")], [0, 2, 1, 1, 2])
        self.assertEqual([index(r, 3) for r in ("e0", "e4", "x", None, True, 1.5)], [None] * 6)


class TestLimitsAndStorage(MemoryTestCase):

    def test_culled_memories_are_archived_not_deleted(self):
        older = fact("The user lived in Leeds.", timestamp="2026-01-01T00:00:00")
        newer = fact("The user lives in York.", timestamp="2026-11-01T00:00:00")
        self.manager.memories = [older, newer]
        self.manager.llm = ScriptedLLM(json.dumps({"ranked": ["m2", "m1"]}))

        with patch.object(config.memory, 'max_user_facts', 1):
            self.manager._manage_memory_limits()

        self.assertEqual(self.manager.memories, [newer])
        self.assertEqual(self.manager.archived, [older])
        self.assertEqual(older.archived_reason, "over the user_fact limit")

    def test_round_trip_keeps_the_archive(self):
        kept = fact("The user lives in York.", source="conversation_1.jsonl:3")
        gone = fact("The user lived in Leeds.", archived_at="2026-11-28T02:00:00",
                    archived_reason="updated", superseded_by=kept.id)
        self.manager.memories, self.manager.archived = [kept], [gone]
        self.manager._save_to_file()

        self.manager.memories, self.manager.archived = [], []
        self.manager.load_memories()

        self.assertEqual(self.manager.memories, [kept])
        self.assertEqual(self.manager.archived, [gone])
        self.assertFalse(os.path.exists(self.manager.memory_file + ".tmp"))

    def test_loads_older_files_and_ignores_unknown_fields(self):
        with open(self.manager.memory_file, 'w', encoding='utf-8') as f:
            json.dump({"memories": [{"id": "abc", "content": "The user's name is Sam.",
                                     "category": "user_fact", "timestamp": "2026-01-01T00:00:00",
                                     "importance_score": None, "access_count": 0,
                                     "from_the_future": True}]}, f)

        self.manager.load_memories()

        self.assertEqual([m.id for m in self.manager.memories], ["abc"])
        self.assertIsNone(self.manager.memories[0].source)
        self.assertEqual(self.manager.archived, [])


class TestRecallUse(MemoryTestCase):
    """The extractor marks each memory recalled during the session as used, ignored or contradicted."""

    def setUp(self):
        super().setUp()
        self.cats = fact("The user hates cats.", "preference")
        self.goldfish = fact("The user once had a goldfish named Bubbles.", archived_at="2026-11-02T02:00:00",
                             archived_reason="over the user_fact limit")
        self.manager.memories = [self.cats]
        self.manager.archived = [self.goldfish]
        self.conversation = history(
            ("Can you watch the neighbour's cat this afternoon?",
             "I'd rather take an ice bath than watch over one of those freaks.",
             "2026-11-28T14:00:00", [self.cats, self.goldfish]),
            ("Fine, fine.", "Good.", "2026-11-28T14:05:00"),
        )

    def sleep(self, response):
        return self.run_sleep(response, "• Cat talk.", conversation=self.conversation)

    def test_prompt_lists_recalled_memories_by_code(self):
        llm = self.sleep(recall_ops())
        prompt = llm.prompts[0]
        self.assertIn("m1 [preference, ", prompt)
        self.assertIn("r1 [user_fact, ", prompt)
        self.assertIn("goldfish named Bubbles", prompt)
        self.assertIn("User: Can you watch the neighbour's cat this afternoon?\n"
                      "(Recalled for Kazka before replying: m1, r1)\nKazka: I'd rather", prompt)
        self.assertNotIn("{recalled_memories}", prompt)

    def test_used_memories_are_counted(self):
        self.sleep(recall_ops(("m1", "used"), ("r1", "used")))
        self.assertEqual((self.cats.access_count, self.cats.last_recalled), (1, "2026-11-28T14:00:00"))
        self.assertEqual(self.goldfish.access_count, 1)
        self.assertIn(self.goldfish, self.manager.archived)

    def test_ignored_and_contradicted_change_nothing(self):
        self.sleep(recall_ops(("m1", "ignored"), ("r1", "contradicted")))
        self.assertEqual((self.cats.access_count, self.cats.last_recalled), (0, None))
        self.assertEqual(self.goldfish.access_count, 0)

    def test_bad_verdicts_are_skipped(self):
        self.sleep(json.dumps({"operations": [], "recall_use": [
            {"id": "r9", "use": "used"},          # unknown code
            {"id": "m1", "use": "loved"},          # unknown use
            {"id": "r1", "use": "used"},
            {"id": "r1", "use": "used"},          # repeated
            "not an object",
            {"id": ["m1"], "use": "used"},        # unhashable
        ]}))
        self.assertEqual(self.cats.access_count, 0)
        self.assertEqual(self.goldfish.access_count, 1)

    def test_count_survives_an_update_in_the_same_sleep(self):
        self.sleep(recall_ops(("m1", "used"), operations=[
            {"op": "update", "id": "m1", "content": "The user hates cats, especially the neighbour's.",
             "exchange": "e1"}]))
        new = self.active("The user hates cats, especially the neighbour's.")
        self.assertEqual((new.access_count, new.last_recalled), (1, "2026-11-28T14:00:00"))

    def test_wrong_recalled_archived_memory_can_be_retired(self):
        self.sleep(recall_ops(("r1", "contradicted"), operations=[
            {"op": "retire", "id": "r1", "reason": "The user never had a goldfish."}]))
        self.assertEqual(self.goldfish.archived_reason, "retired: The user never had a goldfish.")
        self.assertEqual(sum(m is self.goldfish for m in self.manager.archived), 1)
        self.assertNotIn(self.goldfish, self.manager.recallable_memories())

    def test_wrong_recalled_archived_memory_can_be_updated(self):
        self.sleep(recall_ops(("r1", "used"), operations=[
            {"op": "update", "id": "r1", "content": "The user once had a goldfish named Bubbles 2.",
             "exchange": "e1"}]))
        new = self.active("The user once had a goldfish named Bubbles 2.")
        self.assertEqual(self.goldfish.superseded_by, new.id)
        self.assertEqual(new.access_count, 1)
        self.assertNotIn(self.goldfish, self.manager.recallable_memories())

    def test_recalled_summary_cannot_be_edited(self):
        summary = fact("- Talked about cats", "conversation")
        self.manager.memories.append(summary)
        self.conversation[0].recall.append({"id": summary.id, "line": summary.content})
        self.sleep(recall_ops(operations=[{"op": "retire", "id": "r2", "reason": "test"}]))
        self.assertIn(summary, self.manager.memories)

    def test_missing_recall_use_is_fine(self):
        self.sleep(ops())
        self.assertEqual(self.cats.access_count, 0)

    def test_no_recall_no_section(self):
        llm = self.run_sleep(ops(), "• Chat.")
        self.assertIn("OTHER MEMORIES RECALLED THIS SESSION (code [category, when recorded]: content):\n(none)",
                      llm.prompts[0])
        self.assertNotIn("Recalled for", llm.prompts[0])

    def test_recall_ids_are_saved_in_the_log(self):
        with tempfile.TemporaryDirectory() as log_dir:
            self.manager.log_dir = log_dir
            path = self.manager.save_conversation_log(self.conversation)
            with open(path, encoding='utf-8') as f:
                entries = [json.loads(line) for line in f]
        self.assertEqual(entries[0]["recalled"], [self.cats.id, self.goldfish.id])
        self.assertNotIn("recalled", entries[1])

    def test_last_recalled_round_trips(self):
        self.sleep(recall_ops(("m1", "used")))
        self.manager.load_memories()
        loaded = next(m for m in self.manager.memories if m.content == "The user hates cats.")
        self.assertEqual(loaded.last_recalled, "2026-11-28T14:00:00")


if __name__ == '__main__':
    unittest.main()
