"""
Tests for per-turn recall (core/recall.py): the memory vector index,
scoring and packing the [RECALL] note, how the note reaches the model, and
the engine attaching it to user turns.

Uses a small bag-of-words embedder, so no model download is needed. The
real MiniLM model is exercised by tests/test_recall_eval.py.
"""

import hashlib
import os
import re
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tests.support import FakeLLM, wait_until  # noqa: E402  (isolates settings first)
from core.config import RecallConfig, config  # noqa: E402
from core.engine import AssistantEngine  # noqa: E402
from core.llm_interface import Complete, ContentChunk, HistoryMessage  # noqa: E402
from core.memory_manager import Memory, MemoryManager  # noqa: E402
from core.requests import WakeRequest  # noqa: E402
from core.recall import (  # noqa: E402
    RECALL_HEADER, MemoryVectorIndex, RecallService, format_recall_note,
    is_recallable, recall_line, shown_recall_ids,
)

NOW = datetime(2026, 12, 1, 12, 0, 0)
STOPWORDS = {"the", "a", "an", "is", "to", "of", "and", "my", "your", "you", "i", "what",
             "s", "user", "user's", "do", "did", "how", "was", "about", "in", "on", "for"}


class WordEmbedder:
    """Hashes content words into a normalised vector; counts every text it embeds."""

    model_name = "test-words"

    def __init__(self, dim=256):
        self.dim = dim
        self.embedded = []

    def embed(self, texts):
        self.embedded.extend(texts)
        rows = []
        for text in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for word in re.findall(r"[a-z']+", text.lower()):
                if word in STOPWORDS:
                    continue
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = np.linalg.norm(v)
            rows.append(v / norm if norm else v)
        return np.array(rows, dtype=np.float32).reshape(len(texts), self.dim)

    def embed_one(self, text):
        return self.embed([text])[0]


def memory(content, category="user_fact", timestamp="2026-11-01T10:00:00", **extra):
    return Memory(id="", content=content, category=category, timestamp=timestamp, **extra)


def settings(**overrides):
    s = RecallConfig(enabled=True)
    for key, value in overrides.items():
        setattr(s, key, value)
    return s


class TestRecallText(unittest.TestCase):

    def test_line_shows_kind_and_age(self):
        m = memory("The user's sister Marta lives in Lisbon.", timestamp="2026-11-10T09:00:00")
        self.assertEqual(recall_line(m, NOW), "(about the user, 3 weeks ago) The user's sister Marta lives in Lisbon.")

    def test_same_day_memory_reads_today(self):
        m = memory("Kazka likes foxes.", category="self_fact", timestamp="2026-12-01T08:00:00")
        self.assertEqual(recall_line(m, NOW), "(about you, today) Kazka likes foxes.")

    def test_summary_bullets_fold_onto_one_line(self):
        m = memory("- Talked about the garden\n- Planned tomatoes", category="conversation",
                   timestamp="2026-11-30T08:00:00")
        self.assertEqual(recall_line(m, NOW),
                         "(past conversation, yesterday) Talked about the garden; Planned tomatoes")

    def test_long_memory_is_cut(self):
        line = recall_line(memory("word " * 200), NOW)
        self.assertLessEqual(len(line), 300)
        self.assertTrue(line.endswith("…"))

    def test_note_format(self):
        note = format_recall_note([{"id": "a", "line": "(event, today) One"},
                                   {"id": "b", "line": "(event, today) Two"}])
        self.assertEqual(note, f"{RECALL_HEADER}\n- (event, today) One\n- (event, today) Two")


class TestRecallable(unittest.TestCase):

    def test_active_memories_are_recallable(self):
        self.assertTrue(is_recallable(memory("x"), archived=False))

    def test_archived_over_a_limit_is_recallable(self):
        m = memory("x", archived_at="2026-11-02", archived_reason="over the user_fact limit")
        self.assertTrue(is_recallable(m, archived=True))

    def test_superseded_and_retired_are_not(self):
        for reason, by in (("updated", "new-id"), ("merged", "new-id"), ("retired: moved away", None)):
            m = memory("x", archived_at="2026-11-02", archived_reason=reason, superseded_by=by)
            self.assertFalse(is_recallable(m, archived=True), reason)

    def test_manager_lists_active_and_culled(self):
        manager = MemoryManager.__new__(MemoryManager)
        active = memory("active")
        culled = memory("culled", archived_reason="over the event limit")
        retired = memory("retired", archived_reason="retired: done")
        manager.memories = [active]
        manager.archived = [culled, retired]
        self.assertEqual(manager.recallable_memories(), [active, culled])


class TestMemoryVectorIndex(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "idx", "memory_index.npz")
        self.embedder = WordEmbedder()

    def test_sync_embeds_only_new_or_changed(self):
        a, b = memory("apples"), memory("bananas")
        index = MemoryVectorIndex(self.path, "test-words")
        self.assertEqual(index.sync([a, b], self.embedder.embed), 2)
        self.assertEqual(index.sync([a, b], self.embedder.embed), 0)
        b.content = "blueberries"
        c = memory("cherries")
        self.assertEqual(index.sync([a, b, c], self.embedder.embed), 2)
        self.assertEqual(self.embedder.embedded[-2:], ["blueberries", "cherries"])

    def test_sync_drops_removed_memories(self):
        a, b = memory("apples"), memory("bananas")
        index = MemoryVectorIndex(self.path, "test-words")
        index.sync([a, b], self.embedder.embed)
        index.sync([b], self.embedder.embed)
        self.assertEqual(index.ids, [b.id])
        self.assertEqual(index.vectors.shape, (1, 256))

    def test_save_and_load_round_trip(self):
        a = memory("apples")
        index = MemoryVectorIndex(self.path, "test-words")
        index.sync([a], self.embedder.embed)
        index.save()
        loaded = MemoryVectorIndex(self.path, "test-words")
        self.assertTrue(loaded.load())
        self.assertEqual(loaded.ids, [a.id])
        np.testing.assert_allclose(loaded.vectors, index.vectors)
        self.assertEqual(loaded.sync([a], self.embedder.embed), 0)

    def test_other_model_is_not_loaded(self):
        index = MemoryVectorIndex(self.path, "test-words")
        index.sync([memory("apples")], self.embedder.embed)
        index.save()
        self.assertFalse(MemoryVectorIndex(self.path, "another-model").load())

    def test_no_path_keeps_index_in_memory(self):
        index = MemoryVectorIndex(None, "test-words")
        index.sync([memory("apples")], self.embedder.embed)
        index.save()
        self.assertFalse(index.load())


class TestRecallService(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.embedder = WordEmbedder()
        self.sister = memory("The user's sister Marta lives in Lisbon.")
        self.cats = memory("The user hates cats.", category="preference")
        self.garden = memory("- Planned the vegetable garden\n- Tomatoes by the fence",
                             category="conversation", timestamp="2026-11-20T19:00:00")
        self.job = memory("The user works night shifts at the hospital.")

    def service(self, memories, bank=(), **overrides):
        s = RecallService(self.embedder, os.path.join(self.tmp.name, "m.npz"), settings(**overrides))
        s.refresh(memories, bank)
        return s

    def test_recalls_the_matching_memory(self):
        s = self.service([self.sister, self.cats, self.job])
        items = s.recall("Marta called from Lisbon today", now=NOW)
        self.assertEqual([i['id'] for i in items], [self.sister.id])
        self.assertIn("Marta lives in Lisbon", items[0]['line'])
        self.assertIsNotNone(s.last_latency_ms)

    def test_nothing_below_the_threshold(self):
        s = self.service([self.sister, self.cats])
        self.assertEqual(s.recall("Tell me something nice please", now=NOW), [])

    def test_memory_bank_is_left_out_by_default(self):
        s = self.service([self.sister, self.cats], bank=[self.sister.id])
        self.assertEqual(s.recall("Marta called from Lisbon", now=NOW), [])
        s = self.service([self.sister, self.cats], bank=[self.sister.id], include_memory_bank=True)
        self.assertEqual([i['id'] for i in s.recall("Marta called from Lisbon", now=NOW)], [self.sister.id])

    def test_already_shown_is_left_out(self):
        s = self.service([self.sister])
        self.assertEqual(s.recall("Marta called from Lisbon", shown_ids={self.sister.id}, now=NOW), [])

    def test_short_turns_skip_recall(self):
        s = self.service([self.cats], min_words=3)
        self.assertEqual(s.recall("cats hates", now=NOW), [])
        self.assertEqual(len(s.recall("hates cats indeed", now=NOW)), 1)

    def test_max_items(self):
        many = [memory(f"The user collects cats number {n}.") for n in range(8)]
        s = self.service(many, max_items=3, min_score=0.0)
        self.assertEqual(len(s.recall("tell me about the cats", now=NOW)), 3)

    def test_token_budget(self):
        many = [memory(f"The user collects cats number {n}. " + "padding " * 20) for n in range(5)]
        s = self.service(many, max_tokens=80, min_score=0.0)
        items = s.recall("tell me about the cats", now=NOW)
        self.assertGreaterEqual(len(items), 1)
        note = format_recall_note(items)
        self.assertLessEqual(len(note), 80 * 4 + 10)

    def test_facts_come_before_episodes(self):
        tomatoes = memory("The user grows tomatoes by the fence.")
        s = self.service([self.garden, tomatoes], min_score=0.1)
        items = s.recall("how are the tomatoes by the fence doing", now=NOW)
        self.assertEqual([i['id'] for i in items], [tomatoes.id, self.garden.id])

    def test_recency_breaks_ties(self):
        old = memory("The user plays chess.", timestamp="2025-06-01T10:00:00")
        new = memory("The user plays chess!", timestamp="2026-11-30T10:00:00")
        s = self.service([old, new], min_score=0.0)
        scored = s.score("chess tonight?", now=NOW)
        self.assertEqual(scored[0][2].id, new.id)
        self.assertAlmostEqual(scored[0][1], scored[1][1], places=5)

    def test_refresh_replaces_the_set(self):
        s = self.service([self.sister])
        s.refresh([self.cats])
        self.assertEqual(s.size, 1)
        self.assertEqual(s.recall("Marta called from Lisbon", now=NOW), [])

    def test_empty_service_recalls_nothing(self):
        s = self.service([])
        self.assertEqual(s.recall("Marta called from Lisbon", now=NOW), [])

    def test_aware_timestamps(self):
        m = memory("The user plays chess.", timestamp="2026-11-30T10:00:00+00:00")
        s = self.service([m], min_score=0.0)
        self.assertEqual(len(s.recall("chess tonight?", now=NOW)), 1)


class TestRecallInHistory(unittest.TestCase):

    ITEMS = [{"id": "m-1", "line": "(about the user, 3 weeks ago) The user hates cats."}]

    def test_note_follows_the_tagged_user_text(self):
        msg = HistoryMessage(role="user", content="Can you watch my cat?", source="VAD", recall=self.ITEMS)
        self.assertEqual(msg.api_content(),
                         "[VAD] Can you watch my cat?\n\n" + format_recall_note(self.ITEMS))
        self.assertEqual(msg.content, "Can you watch my cat?")
        self.assertEqual(msg.extract_text(), "Can you watch my cat?")

    def test_note_is_a_text_block_after_images(self):
        content = [{"type": "text", "text": "Look"}, {"type": "image", "media_type": "image/png", "data": "x"}]
        msg = HistoryMessage(role="user", content=content, source="WEB", recall=self.ITEMS)
        blocks = msg.api_content()
        self.assertEqual(blocks[0]["text"], "[WEB] Look")
        self.assertEqual(blocks[1]["type"], "image")
        self.assertEqual(blocks[2], {"type": "text", "text": format_recall_note(self.ITEMS)})
        self.assertEqual(len(content), 2)

    def test_no_recall_no_note(self):
        msg = HistoryMessage(role="user", content="hi", source="TEXT")
        self.assertEqual(msg.api_content(), "[TEXT] hi")

    def test_both_wire_formats_carry_the_note(self):
        from core.anthropic_llm_interface import AnthropicLLMInterface
        from core.llm_interface import LLMInterface
        msg = HistoryMessage(role="user", content="Can you watch my cat?", source="TEXT", recall=self.ITEMS)
        for cls in (LLMInterface, AnthropicLLMInterface):
            wire = cls(system_prompt="x")._serialize_history([msg])
            self.assertIn("[RECALL]", str(wire[0]["content"]), cls.__name__)

    def test_shown_ids_and_derived_log(self):
        history = [
            HistoryMessage(role="user", content="cat?", recall=self.ITEMS, timestamp="2026-12-01T10:00:00"),
            HistoryMessage(role="assistant", content="No."),
            HistoryMessage(role="user", content="ok", timestamp="2026-12-01T10:01:00"),
            HistoryMessage(role="assistant", content="Fine."),
        ]
        self.assertEqual(shown_recall_ids(history), {"m-1"})
        log = MemoryManager.derive_conversation_log(history)
        self.assertEqual(log[0]["recalled"], ["m-1"])
        self.assertNotIn("recalled", log[1])


class RecordingLLM(FakeLLM):
    """A FakeLLM that keeps what the model was sent on each call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sent = []

    def query(self, user_message=None, conversation_history=None, tools=None, streaming=False):
        self.sent.append([m.api_content() for m in conversation_history or []])
        return super().query(user_message, conversation_history, tools, streaming)


class StubRecall:
    def __init__(self, items=None, error=None):
        self.items = items or []
        self.error = error
        self.calls = []
        self.last_latency_ms = 1.0
        self.refreshed = []

    def recall(self, text, shown_ids=(), now=None):
        self.calls.append((text, set(shown_ids)))
        if self.error:
            raise self.error
        return list(self.items)

    def refresh(self, memories, bank_ids=()):
        self.refreshed.append((list(memories), set(bank_ids)))

    size = 0


class TestEngineRecall(unittest.TestCase):

    ITEMS = [{"id": "m-1", "line": "(preference, last week) The user hates cats.", "score": 0.7}]

    def setUp(self):
        self.engine = AssistantEngine()
        self.engine.tool_manager = None
        self.thread = threading.Thread(target=self.engine.run, daemon=True)
        self.engine.engine_thread = self.thread
        self.thread.start()
        self.assertTrue(wait_until(lambda: self.engine.running))
        self.addCleanup(self._stop)

    def _stop(self):
        if self.engine.running:
            self.engine.shutdown(save_memories=False)
        self.thread.join(timeout=5)

    def use(self, *replies):
        llm = RecordingLLM([[ContentChunk(r), Complete()] for r in replies])
        self.engine.conversation_manager.llm_interface = llm
        return llm

    @property
    def history(self):
        return self.engine.conversation_manager.conversation_history

    def run_turn(self, text, source='TEXT'):
        count = len(self.history)
        self.engine.process_input(text, {'source': source})
        self.assertTrue(wait_until(lambda: len(self.history) >= count + 2 and self.engine._turn is None))

    def test_user_turn_gets_the_note(self):
        self.engine.recall_service = StubRecall(self.ITEMS)
        llm = self.use("Absolutely not.")
        self.run_turn("Can you watch my cat this afternoon?")

        self.assertEqual(self.history[0].recall, self.ITEMS)
        self.assertEqual(self.history[0].content, "Can you watch my cat this afternoon?")
        self.assertTrue(llm.sent[0][-1].endswith(format_recall_note(self.ITEMS)))

    def test_shown_ids_come_from_history(self):
        stub = StubRecall(self.ITEMS)
        self.engine.recall_service = stub
        self.use("No.", "Still no.")
        self.run_turn("Can you watch my cat?")
        self.run_turn("Please watch the cat")
        self.assertEqual(stub.calls[0][1], set())
        self.assertEqual(stub.calls[1][1], {"m-1"})

    def test_recall_off_means_no_note(self):
        self.engine.recall_service = None
        llm = self.use("Hi.")
        self.run_turn("Can you watch my cat?")
        self.assertIsNone(self.history[0].recall)
        self.assertNotIn("[RECALL]", llm.sent[0][-1])

    def test_failed_recall_still_answers(self):
        self.engine.recall_service = StubRecall(error=RuntimeError("model gone"))
        self.use("Hi.")
        self.run_turn("Can you watch my cat?")
        self.assertIsNone(self.history[0].recall)
        self.assertEqual(self.history[1].content, "Hi.")

    def test_system_wakes_get_no_recall(self):
        stub = StubRecall(self.ITEMS)
        self.engine.recall_service = stub
        self.use("Time to check the oven!")
        count = len(self.history)
        self.engine.request_queue.put(WakeRequest(timer_id="t1", delay_description="10 minutes",
                                                  reason="oven"))
        self.assertTrue(wait_until(lambda: len(self.history) >= count + 2 and self.engine._turn is None))
        self.assertEqual(stub.calls, [])

    def test_memory_refresh_passes_the_bank(self):
        stub = StubRecall()
        self.engine.recall_service = stub
        manager = self.engine.memory_manager
        bank = memory("The user hates cats.", category="preference")
        culled = memory("The user once owned a goldfish.", archived_reason="over the user_fact limit")
        manager.load_memories = lambda: None
        manager.memories = [bank]
        manager.archived = [culled]
        self.engine._initialize_memory()
        memories, bank_ids = stub.refreshed[-1]
        self.assertEqual([m.id for m in memories], [bank.id, culled.id])
        self.assertEqual(bank_ids, {bank.id})


class TestInitializeRecall(unittest.TestCase):

    def test_disabled_by_default(self):
        engine = AssistantEngine()
        engine._initialize_recall()
        self.assertIsNone(engine.recall_service)

    def test_missing_model_disables_recall(self):
        engine = AssistantEngine()
        engine.config = SimpleNamespace(
            recall=settings(),
            conversation_search=SimpleNamespace(model_path="/nonexistent/dir/model.onnx",
                                                tokenizer_path="/nonexistent/dir/tok.json",
                                                index_dir="/nonexistent/dir"))
        import core.embedder as embedder_module
        original = embedder_module.Embedder._download
        embedder_module.Embedder._download = lambda self, url, path, what: (_ for _ in ()).throw(
            RuntimeError("offline"))
        try:
            engine._initialize_recall()
        finally:
            embedder_module.Embedder._download = original
        self.assertIsNone(engine.recall_service)


if __name__ == '__main__':
    unittest.main()
