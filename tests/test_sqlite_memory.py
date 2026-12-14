"""
Tests for sleep on the SQLite store ([memory] backend = "sqlite"):
encoding a session into episodes and entities, showing the sleep update
only the related facts, evidence and validity for what it changes, recall
use on episodes, fading and reinforcement, the memory bank, the fallback
when encoding fails, rolling back a failed sleep, and the backup export.
Uses a scripted fake LLM, so no server is needed.
"""

import importlib
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests.support  # noqa: F401  (isolates settings before core is imported)
from core.config import MemoryConfig, config
import core.memory_manager as memory_module
from core.memory_manager import Memory, MemoryManager, create_memory_manager
from core.memory_store import ABOUT, CO_OCCURS, MENTIONS, Episode, MemoryStore
from core.sqlite_memory import SqliteMemoryManager
from tests.test_memory_manager import PROMPTS_DIR, ScriptedLLM, history, ops

LOG_PATH = os.path.join("log", "conversation_20261128_020000.jsonl")

MARTA_CHAT = history(
    ("My sister Marta is visiting from Lisbon on the 20th.", "Lovely! What will you do?",
     "2026-11-28T09:00:00"),
    ("We'll drive to the coast with her.", "That sounds like a good day.", "2026-11-28T09:05:00"),
    ("Also, the oven broke again.", "Again? That oven has a grudge.", "2026-11-28T09:30:00"),
)


def episodes_json(*episodes):
    return json.dumps({"episodes": list(episodes)})


MARTA_EPISODES = episodes_json(
    {"exchanges": ["e1", "e2"], "title": "Marta's visit",
     "summary": "The user's sister Marta visits from Lisbon on 2026-12-20; they'll drive to the coast.",
     "entities": [{"name": "Marta", "type": "person", "aliases": ["my sister", "her"]},
                  {"name": "Lisbon", "type": "place", "aliases": []}],
     "valence": 0.6, "arousal": 0.3, "importance": 4, "personality_impact": 0, "impact_kind": None},
    {"exchanges": "e3", "title": "Broken oven", "summary": "The user's oven broke again.",
     "entities": [{"name": "the oven", "type": "thing", "aliases": ["oven"]}],
     "valence": -0.3, "importance": 2, "personality_impact": 0.2, "impact_kind": "mood"},
)


def fact(content, category="user_fact", timestamp="2026-11-01T10:00:00", **extra):
    return Memory(id="", content=content, category=category, timestamp=timestamp, **extra)


def memory_settings(**overrides):
    s = MemoryConfig()
    s.backend = "sqlite"
    for key, value in overrides.items():
        setattr(s, key, value)
    return s


class SqliteTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "kazka_memory.db")
        self.json_path = os.path.join(self.tmp.name, "assistant_memories.json")
        self.manager = self.make_manager()

    def make_manager(self, **overrides):
        with patch.object(config.memory, 'prompts_dir', PROMPTS_DIR), \
                patch.object(memory_module, 'LLMInterface', Mock()), \
                patch.object(memory_module, 'AnthropicLLMInterface', Mock()):
            manager = SqliteMemoryManager(self.db_path, import_from=self.json_path,
                                          settings=memory_settings(**overrides))
        self.addCleanup(manager.store.close)
        manager.backup_dir = None
        manager.log_dir = None
        return manager

    def run_sleep(self, *responses, conversation=MARTA_CHAT, manager=None):
        manager = manager or self.manager
        manager.llm = ScriptedLLM(*responses)
        manager.process_and_save(conversation, log_path=LOG_PATH)
        self.assertEqual(manager.llm.responses, [], "every scripted answer should be used")
        return manager.llm

    def seed(self, *facts):
        self.manager.memories = list(facts)
        self.manager._save_to_file()

    def reopened(self):
        manager = self.make_manager()
        manager.load_memories()
        return manager

    def fact_named(self, content, manager=None):
        return next(m for m in (manager or self.manager).memories if m.content == content)


class TestEncoding(SqliteTestCase):

    def test_session_becomes_episodes_with_entities(self):
        llm = self.run_sleep(MARTA_EPISODES, ops())
        self.assertIn("e1", llm.prompts[0])
        self.assertIn("(none yet)", llm.prompts[0])

        manager = self.reopened()
        visit, oven = sorted(manager.episodes, key=lambda e: e.first_line)
        self.assertEqual((visit.title, visit.first_line, visit.last_line), ("Marta's visit", 0, 1))
        self.assertEqual((visit.started_at, visit.ended_at), ("2026-11-28T09:00:00", "2026-11-28T09:05:00"))
        self.assertEqual(visit.log_file, "conversation_20261128_020000.jsonl")
        self.assertEqual((visit.salience, visit.stability), (0.8, manager.settings.important_stability_days))
        self.assertEqual((oven.first_line, oven.last_line, oven.impact_kind), (2, 2, "mood"))
        self.assertEqual(oven.stability, manager.settings.stability_days)

        entities = {e.name: e for e in manager.store.entities().values()}
        self.assertEqual(set(entities), {"Marta", "Lisbon", "the oven"})
        self.assertEqual(set(entities["Marta"].aliases), {"marta", "my sister"})  # "her" is unusable
        mentions = {(src, dst) for src, dst, _, _ in manager.store.edges(MENTIONS)}
        self.assertIn((visit.id, entities["Marta"].id), mentions)
        self.assertIn((oven.id, entities["the oven"].id), mentions)
        co = {(src, dst) for src, dst, _, _ in manager.store.edges(CO_OCCURS)}
        self.assertEqual(co, {(entities["Marta"].id, entities["Lisbon"].id),
                              (entities["Lisbon"].id, entities["Marta"].id)})

    def test_known_entities_are_shown_next_time(self):
        self.run_sleep(MARTA_EPISODES, ops())
        llm = self.run_sleep(episodes_json(), ops())
        self.assertIn("Marta (person): my sister", llm.prompts[0])
        self.assertIn("Lisbon (place)", llm.prompts[0])

    def test_episodes_are_the_memory_bank_summaries(self):
        self.run_sleep(MARTA_EPISODES, ops())
        bank = self.manager.get_recent_context()
        self.assertEqual([m.category for m in bank], ["conversation", "conversation"])
        self.assertTrue(bank[0].content.startswith("Broken oven: "))  # newest first

    def test_bad_answer_falls_back_to_a_plain_summary(self):
        self.run_sleep("Sorry, I can't do JSON today.", "• Marta is visiting.\n• The oven broke.", ops())
        (episode,) = self.manager.episodes
        self.assertEqual(episode.summary, "• Marta is visiting.\n• The oven broke.")
        self.assertEqual((episode.first_line, episode.last_line), (0, 2))
        self.assertEqual(self.manager.store.entities(), {})

    def test_an_empty_episode_list_is_respected(self):
        self.run_sleep(episodes_json(), ops())
        self.assertEqual(self.manager.episodes, [])

    def test_invalid_episodes_are_skipped(self):
        self.run_sleep(episodes_json(
            {"exchanges": ["e9"], "summary": "Out of range."},
            {"exchanges": ["e3", "e1"], "summary": "Backwards."},
            {"exchanges": ["e1"], "summary": ""},
            {"exchanges": ["e1", "e2"], "summary": "Fine.", "importance": "high", "valence": 7,
             "entities": [{"name": "Marta", "type": "alien"}, {"name": ""}, "Lisbon"]},
        ), ops())
        (episode,) = self.manager.episodes
        self.assertEqual((episode.summary, episode.salience, episode.valence), ("Fine.", 0.6, 1.0))
        (marta,) = self.manager.store.entities().values()
        self.assertEqual(marta.type, "thing")


class TestFacts(SqliteTestCase):

    def test_new_fact_records_its_episode_and_importance(self):
        self.run_sleep(MARTA_EPISODES, ops(
            {"op": "add", "content": "The user's sister Marta lives in Lisbon.", "category": "user_fact",
             "exchange": "e1", "importance": 4},
            {"op": "add", "content": "The user's oven keeps breaking.", "category": "event", "exchange": "e3"}))

        manager = self.reopened()
        sister = self.fact_named("The user's sister Marta lives in Lisbon.", manager)
        self.assertEqual((sister.salience, sister.stability), (0.8, manager.settings.important_stability_days))
        self.assertEqual(sister.valid_from, "2026-11-28T09:00:00")
        visit = next(e for e in manager.episodes if e.title == "Marta's visit")
        self.assertEqual(manager.store.evidence_for(sister.id), [(visit.id, 0)])

        oven = self.fact_named("The user's oven keeps breaking.", manager)
        self.assertEqual(oven.salience, 0.5)
        self.assertIsNone(oven.stability)

        # Facts point at the entities their words name
        entities = {e.name: e.id for e in manager.store.entities().values()}
        about = {(src, dst) for src, dst, _, _ in manager.store.edges(ABOUT)}
        self.assertIn((sister.id, entities["Marta"]), about)
        self.assertIn((sister.id, entities["Lisbon"]), about)
        self.assertIn((oven.id, entities["the oven"]), about)

    def test_update_closes_the_old_fact(self):
        old = fact("The user's sister Marta lives in Porto.", importance_score=0.9, salience=0.9)
        self.seed(old)
        self.manager.store.add_evidence(old.id, "old-episode", 4)

        self.run_sleep(MARTA_EPISODES, ops(
            {"op": "update", "id": "m1", "content": "The user's sister Marta lives in Lisbon.",
             "exchange": "e1"}))

        manager = self.reopened()
        new = self.fact_named("The user's sister Marta lives in Lisbon.", manager)
        (closed,) = manager.archived
        self.assertEqual(closed.valid_to, new.valid_from)
        self.assertEqual(closed.superseded_by, new.id)
        self.assertEqual(new.salience, 0.9)
        self.assertEqual(new.stability, manager.settings.important_stability_days)
        visit = next(e for e in manager.episodes if e.title == "Marta's visit")
        self.assertEqual(set(manager.store.evidence_for(new.id)), {(visit.id, 0), ("old-episode", 4)})
        self.assertIn((new.id, old.id, "supersedes", 1.0), manager.store.edges("supersedes"))

    def test_retire_sets_valid_to(self):
        oven = fact("The user's oven works fine.", "event")
        self.seed(oven)
        self.run_sleep(MARTA_EPISODES, ops({"op": "retire", "id": "m1", "reason": "It broke."}))
        (retired,) = self.reopened().archived
        self.assertIsNotNone(retired.valid_to)
        self.assertEqual(retired.archived_reason, "retired: It broke.")

    def test_sleep_update_sees_only_related_facts_when_there_are_many(self):
        self.manager = self.make_manager(reconcile_max_facts=2)
        self.run_sleep(MARTA_EPISODES, ops())  # Marta becomes a known entity
        sister = fact("Marta is a nurse.")
        recalled = fact("The user hates cats.", "preference")
        others = [fact(f"The user once visited museum number {n}.") for n in range(4)]
        self.seed(sister, recalled, *others)

        chat = history(("Marta called today.", "How is she?", "2026-11-29T10:00:00", [recalled]),
                       ("Fine, just tired.", "Glad to hear.", "2026-11-29T10:05:00"))
        llm = self.run_sleep(episodes_json(), ops(), conversation=chat)
        prompt = llm.prompts[1]
        self.assertIn("Marta is a nurse.", prompt)
        self.assertIn("The user hates cats.", prompt)
        self.assertNotIn("museum", prompt)
        self.assertEqual(len(self.manager.memories), 6)

    def test_all_facts_are_shown_while_they_fit(self):
        self.seed(*[fact(f"The user once visited museum number {n}.") for n in range(3)])
        llm = self.run_sleep(episodes_json(), ops())
        self.assertEqual(llm.prompts[1].count("museum number"), 3)


class TestRecallUseAndFading(SqliteTestCase):

    def test_used_episode_is_reinforced_and_logged(self):
        self.run_sleep(MARTA_EPISODES, ops())
        visit = next(v for v in self.manager._episode_views.values() if "Marta" in v.content)
        stability = visit.stability

        chat = history(("When is my sister coming again?", "On the 20th.", "2026-11-29T10:00:00", [visit]),
                       ("Right, thanks.", "Any time.", "2026-11-29T10:01:00"))
        llm = self.run_sleep(episodes_json(), json.dumps({"operations": [], "recall_use": [
            {"id": "r1", "use": "used"}]}), conversation=chat)
        self.assertIn("r1 [conversation, ", llm.prompts[1])

        manager = self.reopened()
        episode = next(e for e in manager.episodes if e.id == visit.id)
        self.assertEqual((episode.recall_count, episode.last_recalled), (1, "2026-11-29T10:00:00"))
        self.assertAlmostEqual(episode.stability, stability * manager.settings.stability_growth)
        rows = manager.store.export()['recall_log']
        self.assertEqual([(r['item_id'], r['used']) for r in rows], [(visit.id, 1)])

    def test_old_weak_memories_fade_and_pinned_ones_do_not(self):
        long_ago = (datetime.now() - timedelta(days=400)).isoformat()
        faint = fact("The user once tried knitting.", timestamp=long_ago, salience=0.3)
        pinned = fact("The user's name is Alan.", timestamp=long_ago, salience=0.3, pinned=True)
        fresh = fact("The user likes jazz.", "preference", timestamp=datetime.now().isoformat())
        self.seed(faint, pinned, fresh)

        manager = self.reopened()
        states = {m.content: m.state for m in manager.memories}
        self.assertEqual(states, {"The user once tried knitting.": "faded",
                                  "The user's name is Alan.": "active", "The user likes jazz.": "active"})
        recallable = {m.content for m in manager.recallable_memories()}
        self.assertNotIn("The user once tried knitting.", recallable)
        # A faded fact still fills an otherwise empty slot in the bank
        self.assertIn("The user once tried knitting.", {m.content for m in manager.get_recent_context()})

    def test_used_faded_memory_comes_back(self):
        long_ago = (datetime.now() - timedelta(days=400)).isoformat()
        faint = fact("The user once tried knitting.", timestamp=long_ago, salience=0.3)
        self.seed(faint)
        self.manager.load_memories()
        faint = self.manager.memories[0]
        self.assertEqual(faint.state, "faded")
        chat = history(("Remember my knitting phase?", "The scarf!", datetime.now().isoformat(), [faint]),
                       ("Ha, yes.", "It was lovely.", datetime.now().isoformat()))
        self.run_sleep(episodes_json(), json.dumps({"operations": [], "recall_use": [
            {"id": "m1", "use": "used"}]}), conversation=chat)
        self.assertEqual(self.reopened().memories[0].state, "active")

    def test_no_caps_and_no_ranking_call(self):
        self.seed(*[fact(f"The user knows fact number {n}.") for n in range(config.memory.max_user_facts + 5)])
        # Only the encoding and update answers are scripted: a ranking call would fail the test
        self.run_sleep(episodes_json(), ops())
        manager = self.reopened()
        self.assertEqual(len(manager.memories), config.memory.max_user_facts + 5)
        self.assertEqual(manager.archived, [])
        bank = [m for m in manager.get_recent_context() if m.category == "user_fact"]
        self.assertEqual(len(bank), config.memory.max_user_facts)


class TestSafety(SqliteTestCase):

    def test_failed_sleep_writes_nothing(self):
        self.seed(fact("The user hates cats.", "preference"))
        before = self.manager.store.counts()
        with patch.object(SqliteMemoryManager, '_record_changes', side_effect=RuntimeError("boom")):
            self.run_sleep(MARTA_EPISODES, ops({"op": "add", "content": "The user has a sister.",
                                                "category": "user_fact"}))
        after = self.manager.store.counts()
        # Only the sleep queue changed: the session waits for the next sleep
        self.assertEqual((after.pop('sleep_queue'), before.pop('sleep_queue')), (1, 0))
        self.assertEqual(after, before)
        self.assertEqual([m.content for m in self.manager.memories], ["The user hates cats."])
        self.assertEqual(self.manager.episodes, [])
        (waiting,) = self.manager.store.pending_sessions()
        self.assertEqual((waiting['log_file'], waiting['attempts']), (os.path.abspath(LOG_PATH), 1))

    def test_backup_export_before_sleep(self):
        self.seed(fact("The user hates cats.", "preference"))
        self.manager.backup_dir = os.path.join(self.tmp.name, "backups")
        self.run_sleep(episodes_json(), ops())
        (name,) = os.listdir(self.manager.backup_dir)
        self.assertTrue(name.startswith("kazka_memory_backup_"))
        with open(os.path.join(self.manager.backup_dir, name), encoding='utf-8') as f:
            self.assertEqual([f['content'] for f in json.load(f)['facts']], ["The user hates cats."])

    def test_first_start_imports_the_json_file(self):
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump({"memories": [{"id": "f1", "content": "The user hates cats.", "category": "preference",
                                     "timestamp": "2026-11-01T10:00:00"}]}, f)
        self.manager.load_memories()
        self.assertEqual([m.id for m in self.manager.memories], ["f1"])
        # Cleared later, it isn't imported again
        self.manager.clear_all_memories()
        self.manager.load_memories()
        self.assertEqual(self.manager.memories, [])

    def test_clear_all_memories(self):
        self.run_sleep(MARTA_EPISODES, ops({"op": "add", "content": "The user has a sister.",
                                            "category": "user_fact"}))
        self.manager.clear_all_memories()
        self.assertFalse(self.manager.has_memories())
        self.assertTrue(self.manager.store.is_empty())


class TestRecallGraph(SqliteTestCase):

    def test_graph_links_facts_and_episodes_to_entities(self):
        self.run_sleep(MARTA_EPISODES, ops({"op": "add", "content": "The user's sister Marta likes the sea.",
                                            "category": "user_fact", "exchange": "e2"}))
        graph = self.manager.recall_graph()
        marta = next(e.id for e in self.manager.store.entities().values() if e.name == "Marta")
        lisbon = next(e.id for e in self.manager.store.entities().values() if e.name == "Lisbon")
        sea = self.fact_named("The user's sister Marta likes the sea.")
        visit = next(e for e in self.manager.episodes if e.title == "Marta's visit")
        self.assertIn(marta, graph.item_entities[sea.id])
        self.assertIn(marta, graph.item_entities[visit.id])
        self.assertEqual(graph.neighbours[marta], {lisbon})
        self.assertEqual(graph.match("how is my sister?"), {marta})
        self.assertEqual(graph.spans[visit.id], ("2026-11-28T09:00:00", "2026-11-28T09:05:00"))
        self.assertEqual(graph.salience[visit.id], 0.8)


class TestFactory(unittest.TestCase):

    def test_backend_picks_the_manager(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.object(config.memory, 'prompts_dir', PROMPTS_DIR), \
                patch.object(memory_module, 'LLMInterface', Mock()), \
                patch.object(memory_module, 'AnthropicLLMInterface', Mock()):
            s = memory_settings(db_path=os.path.join(tmp.name, "m.db"),
                                file_path=os.path.join(tmp.name, "m.json"))
            manager = create_memory_manager(s)
            self.addCleanup(manager.store.close)
            self.assertIsInstance(manager, SqliteMemoryManager)
            self.assertEqual(manager.db_path, s.db_path)
            s.backend = "json"
            plain = create_memory_manager(s)
            self.assertIs(type(plain), MemoryManager)


class TestEngineWiring(unittest.TestCase):
    """The engine builds the SQLite manager and the recall tool from the settings."""

    def engine(self, backend):
        from core.engine import AssistantEngine
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.object(config.memory, 'backend', backend), \
                patch.object(config.memory, 'db_path', os.path.join(tmp.name, "m.db")):
            engine = AssistantEngine()
        store = getattr(engine.memory_manager, 'store', None)
        if store is not None:
            self.addCleanup(store.close)
        return engine

    @staticmethod
    def initialize_tools(engine):
        # The tool manifest registers its tools when imported and the loader
        # takes them, so a second engine in the same process needs it again
        if 'tools.kazka_tools' in sys.modules:
            importlib.reload(sys.modules['tools.kazka_tools'])
        engine._initialize_tools({})

    def test_sqlite_backend_gets_the_recall_tool(self):
        engine = self.engine("sqlite")
        self.assertIsInstance(engine.memory_manager, SqliteMemoryManager)
        self.initialize_tools(engine)
        tool = engine.tool_manager.get_tool("recall_memories")
        self.assertIsNotNone(tool)
        self.assertIn("memories", tool.execute(query="cats"))

    def test_json_backend_has_no_recall_tool(self):
        engine = self.engine("json")
        self.assertIs(type(engine.memory_manager), MemoryManager)
        self.initialize_tools(engine)
        self.assertIsNone(engine.tool_manager.get_tool("recall_memories"))


if __name__ == '__main__':
    unittest.main()
