"""
Tests for what the SQLite store adds to recall: entity, time, activation
and salience terms in per-turn scoring, vectors kept in the database, and
the recall_memories tool. Uses the word-hashing embedder from
test_recall, so no model is needed.
"""

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests.support  # noqa: F401  (isolates settings before core is imported)
from core.config import config
import core.memory_manager as memory_module
from core.memory_store import ABOUT, MENTIONS, Episode, MemoryStore
from core.recall import RecallGraph, RecallService, StoreVectorIndex
from core.sqlite_memory import SqliteMemoryManager
from tests.test_memory_manager import PROMPTS_DIR
from tests.test_recall import NOW, WordEmbedder, memory, settings
from tests.test_sqlite_memory import memory_settings
from tools.memory_recall import MemoryToolResource, RecallMemoriesTool


def graph_for(aliases, item_entities, neighbours=None, salience=None, spans=None):
    return RecallGraph(aliases=aliases, item_entities=item_entities, neighbours=neighbours or {},
                       salience=salience or {}, spans=spans or {})


class TestGraphScoring(unittest.TestCase):

    def setUp(self):
        self.embedder = WordEmbedder()
        # Old enough that recency adds nothing
        self.nurse = memory("Works night shifts as a nurse.", timestamp="2025-01-01T10:00:00")
        self.lisbon = memory("The flat has a view of the river.", timestamp="2025-01-01T10:00:00")
        self.cats = memory("The user hates cats.", category="preference", timestamp="2025-01-01T10:00:00")
        self.graph = graph_for(
            {"marta": {"E-marta"}, "my sister": {"E-marta"}, "lisbon": {"E-lisbon"}},
            {self.nurse.id: {"E-marta"}, self.lisbon.id: {"E-lisbon"}},
            neighbours={"E-marta": {"E-lisbon"}, "E-lisbon": {"E-marta"}})

    def service(self, memories, graph, **overrides):
        s = RecallService(self.embedder, settings=settings(**overrides))
        s.refresh(memories, graph=graph)
        return s

    def scores(self, service, text, now=NOW):
        return {m.id: score for score, _, m in service.score(text, now=now)}

    TURN = "my sister was tired after night shifts again"

    def test_named_entity_lifts_its_memories_over_the_threshold(self):
        plain = self.service([self.nurse, self.cats], None)
        self.assertEqual(plain.recall(self.TURN, now=NOW), [])
        s = self.service([self.nurse, self.cats], self.graph)
        items = s.recall(self.TURN, now=NOW)
        self.assertEqual([i['id'] for i in items], [self.nurse.id])

    def test_without_a_graph_scores_are_unchanged(self):
        plain = self.service([self.nurse, self.cats], None)
        with_graph = self.service([self.nurse, self.cats], graph_for({}, {}))
        self.assertAlmostEqual(self.scores(plain, "the cats")[self.cats.id],
                               self.scores(with_graph, "the cats")[self.cats.id])

    def test_neighbours_get_half(self):
        s = self.service([self.nurse, self.lisbon, self.cats], self.graph, min_score=0.0)
        scores = self.scores(s, "Marta phoned")
        self.assertAlmostEqual(scores[self.lisbon.id] - scores[self.cats.id],
                               s.settings.entity_weight * 0.5, places=4)

    def test_time_cue_favours_memories_from_then(self):
        then = memory("We went to the coast.", timestamp="2026-11-25T10:00:00")
        before = memory("We went to the coast.", timestamp="2026-10-01T10:00:00")
        s = self.service([then, before], graph_for({}, {}), recency_weight=0.0, min_score=0.0)
        scores = self.scores(s, "what did we do at the coast last week")
        self.assertAlmostEqual(scores[then.id] - scores[before.id], s.settings.time_weight, places=4)

    def test_episode_span_counts_for_time(self):
        episode = memory("Planned the garden.", category="conversation", timestamp="2026-11-30T10:00:00")
        graph = graph_for({}, {}, spans={episode.id: ("2026-11-24T22:00:00", "2026-11-30T10:00:00")})
        s = self.service([episode], graph, min_score=0.0)
        base = self.service([episode], graph_for({}, {}), min_score=0.0, time_weight=0.0)
        self.assertAlmostEqual(self.scores(s, "the garden last week")[episode.id]
                               - self.scores(base, "the garden last week")[episode.id],
                               s.settings.time_weight, places=4)

    def test_follow_up_keeps_the_entity_active(self):
        s = self.service([self.nurse, self.cats], self.graph)
        self.assertEqual(len(s.recall(self.TURN, now=NOW)), 1)
        follow_up = self.scores(s, "what did she say about work")
        fresh = self.service([self.nurse, self.cats], self.graph)
        cold = self.scores(fresh, "what did she say about work")
        self.assertAlmostEqual(follow_up[self.nurse.id] - cold[self.nurse.id], s.settings.activation_weight,
                               places=4)

    def test_activation_fades_over_turns(self):
        s = self.service([self.nurse, self.cats], self.graph)
        s.recall(self.TURN, now=NOW)
        s.recall("anyway what is the weather like", now=NOW)
        self.assertAlmostEqual(s._activation["E-marta"], 0.5)
        s.recall("ok", now=NOW)  # short turns still count as turns
        self.assertAlmostEqual(s._activation["E-marta"], 0.25)
        s.refresh([self.nurse], graph=self.graph)
        self.assertEqual(s._activation, {})

    def test_salience_raises_and_lowers(self):
        a, b = memory("The user plays chess."), memory("The user plays chess.")
        s = self.service([a, b], graph_for({}, {}, salience={a.id: 1.0, b.id: 0.0}), min_score=0.0)
        scores = self.scores(s, "chess tonight")
        self.assertAlmostEqual(scores[a.id] - scores[b.id], s.settings.salience_weight, places=4)


class TestStoreVectorIndex(unittest.TestCase):

    def test_vectors_live_in_the_store(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = MemoryStore(os.path.join(tmp.name, "m.db"))
        self.addCleanup(store.close)
        embedder = WordEmbedder()
        fact = memory("The user hates cats.")
        scene = memory("Planned the garden.", category="conversation")

        index = StoreVectorIndex(store, embedder.model_name)
        self.assertFalse(index.load())
        index.sync([fact, scene], embedder.embed)
        index.save()
        rows = store.conn.execute("SELECT item_id, item_type FROM vector").fetchall()
        self.assertEqual({tuple(r) for r in rows}, {(fact.id, 'fact'), (scene.id, 'episode')})

        embedder.embedded.clear()
        again = StoreVectorIndex(store, embedder.model_name)
        self.assertTrue(again.load())
        again.sync([fact], embedder.embed)
        again.save()
        self.assertEqual(embedder.embedded, [])
        self.assertEqual(list(store.load_vectors(embedder.model_name)), [fact.id])


class TestRecallMemoriesTool(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.object(config.memory, 'prompts_dir', PROMPTS_DIR), \
                patch.object(memory_module, 'LLMInterface', Mock()), \
                patch.object(memory_module, 'AnthropicLLMInterface', Mock()):
            self.manager = SqliteMemoryManager(os.path.join(tmp.name, "m.db"),
                                               import_from=os.path.join(tmp.name, "none.json"),
                                               settings=memory_settings())
        self.addCleanup(self.manager.store.close)
        store = self.manager.store
        now = datetime.now()
        self.week_ago = (now - timedelta(days=7)).replace(microsecond=0).isoformat()
        long_ago = (now - timedelta(days=500)).isoformat()

        self.nurse = memory("Marta works night shifts as a nurse.", timestamp=self.week_ago)
        self.cats = memory("The user hates cats.", category="preference", timestamp=self.week_ago)
        self.knitting = memory("The user once tried knitting a scarf.", timestamp=long_ago, salience=0.2)
        self.manager.memories = [self.nurse, self.cats, self.knitting]
        self.visit = Episode(id="", title="Marta's visit", summary="They planned a day at the coast.",
                             log_file="conversation_x.jsonl", first_line=2, last_line=5,
                             started_at=self.week_ago, ended_at=self.week_ago)
        self.manager.episodes = [self.visit]
        self.manager._save_to_file()
        marta = store.upsert_entity("Marta", "person", ["my sister"])
        store.add_edge(self.nurse.id, marta, ABOUT)
        store.add_edge(self.visit.id, marta, MENTIONS)
        self.manager.load_memories()
        self.tool = RecallMemoriesTool(MemoryToolResource(self.manager))

    def contents(self, result):
        return [m['memory'] for m in result['memories']]

    def test_words_find_facts_and_faded_ones(self):
        result = self.tool.execute(query="knitting scarf")
        self.assertEqual(self.contents(result), ["The user once tried knitting a scarf."])
        self.assertTrue(result['memories'][0]['faded'])

    def test_about_narrows_to_an_entity(self):
        result = self.tool.execute(query="anything", about="my sister")
        self.assertEqual(sorted(self.contents(result)),
                         ["Marta works night shifts as a nurse.", "Marta's visit: They planned a day at the coast."])
        episode = next(m for m in result['memories'] if m['kind'] == "episode")
        self.assertEqual((episode['file'], episode['lines']), ("conversation_x.jsonl", [2, 5]))

    def test_unknown_about_is_searched_as_words(self):
        result = self.tool.execute(query="hates", about="cats")
        self.assertIn("not a known name", result['about'])
        self.assertEqual(self.contents(result), ["The user hates cats."])

    def test_when_narrows_to_a_time(self):
        result = self.tool.execute(query="anything", when="7 days ago")
        self.assertEqual(sorted(self.contents(result)),
                         ["Marta works night shifts as a nurse.", "Marta's visit: They planned a day at the coast.",
                          "The user hates cats."])
        self.assertIn("when", result)

    def test_bad_when_and_empty_query(self):
        self.assertIn("error", self.tool.execute(query="cats", when="the purple era"))
        self.assertIn("error", self.tool.execute(query="  "))

    def test_nothing_found(self):
        result = self.tool.execute(query="submarines")
        self.assertEqual(result['memories'], [])
        self.assertIn("message", result)

    def test_with_the_embedding_model(self):
        tool = RecallMemoriesTool(MemoryToolResource(self.manager, embedder_getter=WordEmbedder))
        result = tool.execute(query="night shifts nurse")
        self.assertEqual(self.contents(result)[0], "Marta works night shifts as a nurse.")


if __name__ == '__main__':
    unittest.main()
