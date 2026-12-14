"""
Tests for the SQLite memory store: the schema, importing the old JSON
memory file, export, entities and aliases, edges, vectors, transactions,
and the import and export command-line tools.
"""

import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests.support  # noqa: F401  (isolates settings before core is imported)
from core.memory_manager import Memory
from core.memory_store import (
    CO_OCCURS, MENTIONS, SCHEMA_VERSION, Episode, MemoryStore, match_aliases,
    normalise_alias, strength,
)
from utils import export_memory, import_memory

OLD_FILE = {
    "memories": [
        {"id": "f1", "content": "The user's sister Marta lives in Lisbon.", "category": "user_fact",
         "timestamp": "2026-10-01T10:00:00", "access_count": 3, "importance_score": 0.9,
         "source": "conversation_20261001_090000.jsonl:4"},
        {"id": "f2", "content": "The user hates cats.", "category": "preference",
         "timestamp": "2026-10-02T10:00:00"},
        {"id": "c1", "content": "- Talked about Marta's visit\n- Planned the coast trip",
         "category": "conversation", "timestamp": "2026-10-01T11:00:00",
         "source": "conversation_20261001_090000.jsonl", "access_count": 1},
    ],
    "archived": [
        {"id": "f3", "content": "The user plays chess.", "category": "user_fact",
         "timestamp": "2026-06-01T10:00:00", "archived_at": "2026-09-01T02:00:00",
         "archived_reason": "over the user_fact limit"},
        {"id": "f4", "content": "The user works at a bakery.", "category": "user_fact",
         "timestamp": "2026-05-01T10:00:00", "archived_at": "2026-09-01T02:00:00",
         "archived_reason": "updated", "superseded_by": "f5"},
        {"id": "c2", "content": "- An old chat", "category": "conversation",
         "timestamp": "2026-05-01T11:00:00", "archived_at": "2026-09-01T02:00:00",
         "archived_reason": "over the conversation limit"},
        {"id": "c3", "content": "- A merged-away chat", "category": "conversation",
         "timestamp": "2026-05-02T11:00:00", "archived_at": "2026-09-01T02:00:00",
         "archived_reason": "merged", "superseded_by": "c9"},
    ],
}


class StoreTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "kazka_memory.db")
        self.store = MemoryStore(self.db_path)
        self.addCleanup(self.store.close)

    def write_old_file(self, data=OLD_FILE):
        path = os.path.join(self.tmp.name, "assistant_memories.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        return path


class TestSchema(StoreTestCase):

    def test_new_store_is_empty_and_versioned(self):
        self.assertTrue(self.store.is_empty())
        self.assertEqual(self.store.conn.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
        self.assertEqual(self.store.counts()['fact'], 0)

    def test_reopening_keeps_the_data(self):
        self.store.save_facts([Memory(id="", content="The user hates cats.", category="preference",
                                      timestamp="2026-11-01T10:00:00", salience=0.7, pinned=True)], [])
        self.store.close()
        store = MemoryStore(self.db_path)
        self.addCleanup(store.close)
        live, archived = store.load_facts()
        self.assertEqual([(m.content, m.salience, m.pinned) for m in live], [("The user hates cats.", 0.7, True)])
        self.assertEqual(archived, [])

    def test_newer_schema_is_refused(self):
        self.store.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        self.store.close()
        with self.assertRaises(RuntimeError):
            MemoryStore(self.db_path)

    def test_episode_round_trip(self):
        episode = Episode(id="", summary="They planned the garden.", title="Garden",
                          log_file="conversation_x.jsonl", first_line=0, last_line=3,
                          started_at="2026-11-20T19:00:00", ended_at="2026-11-20T19:30:00",
                          valence=0.5, salience=0.8)
        self.store.save_episodes([episode])
        loaded = self.store.load_episodes()
        self.assertEqual(loaded, [episode])
        self.assertEqual(loaded[0].text, "Garden: They planned the garden.")
        self.assertEqual(loaded[0].timestamp, "2026-11-20T19:30:00")


class TestTransactions(StoreTestCase):

    def test_failure_rolls_everything_back(self):
        with self.assertRaises(ValueError):
            with self.store.transaction():
                self.store.save_facts([Memory(id="", content="A", category="user_fact",
                                              timestamp="2026-11-01T10:00:00")], [])
                self.store.upsert_entity("Marta", "person")
                raise ValueError("boom")
        self.assertTrue(self.store.is_empty())
        self.assertEqual(self.store.entities(), {})

    def test_nested_transactions_commit_once(self):
        with self.store.transaction():
            with self.store.transaction():
                self.store.set_meta("a", "1")
            self.store.set_meta("b", "2")
        self.assertEqual((self.store.get_meta("a"), self.store.get_meta("b")), ("1", "2"))


class TestImport(StoreTestCase):

    def test_import_maps_the_old_file(self):
        counts = self.store.import_json(self.write_old_file())
        self.assertEqual(counts, {'facts': 2, 'restored': 1, 'archived': 1, 'episodes': 2, 'skipped': 1})

        live, archived = self.store.load_facts()
        self.assertEqual([m.id for m in live], ["f3", "f1", "f2"])
        sister = next(m for m in live if m.id == "f1")
        self.assertEqual((sister.salience, sister.access_count), (0.9, 3))
        self.assertEqual(sister.valid_from, "2026-10-01T10:00:00")
        chess = next(m for m in live if m.id == "f3")
        self.assertIsNone(chess.archived_reason)
        self.assertEqual([(m.id, m.archived_reason, m.superseded_by) for m in archived],
                         [("f4", "updated", "f5")])

        episodes = {e.id: e for e in self.store.load_episodes()}
        self.assertEqual(set(episodes), {"c1", "c2"})
        self.assertEqual(episodes["c1"].log_file, "conversation_20261001_090000.jsonl")
        self.assertEqual(episodes["c1"].recall_count, 1)
        self.assertIsNotNone(self.store.get_meta('imported_from'))

    def test_importing_twice_adds_nothing(self):
        path = self.write_old_file()
        self.store.import_json(path)
        before = self.store.counts()
        counts = self.store.import_json(path)
        self.assertEqual(counts['facts'] + counts['restored'] + counts['archived'] + counts['episodes'], 0)
        self.assertEqual(self.store.counts(), before)


class TestExport(StoreTestCase):

    def test_export_holds_everything_but_vectors(self):
        self.store.import_json(self.write_old_file())
        marta = self.store.upsert_entity("Marta", "person", ["my sister"])
        self.store.add_edge("c1", marta, MENTIONS)
        self.store.add_evidence("f1", "c1", 2)
        self.store.save_vectors("m", [("f1", "fact", "h", np.ones(4, dtype=np.float32))])

        data = self.store.export()
        self.assertEqual(len(data['facts']), 3)
        self.assertEqual(len(data['archived_facts']), 1)
        sister = next(f for f in data['facts'] if f['id'] == "f1")
        self.assertEqual((sister['kind'], sister['recorded_at'], sister['recall_count']),
                         ("user_fact", "2026-10-01T10:00:00", 3))
        self.assertEqual(sister['evidence'], [{'episode': "c1", 'exchange': 2}])
        self.assertEqual([e['name'] for e in data['entities']], ["Marta"])
        self.assertEqual(sorted(data['entities'][0]['aliases']), ["marta", "my sister"])
        self.assertEqual(data['edges'], [{'src': "c1", 'dst': marta, 'rel': MENTIONS, 'weight': 1.0}])
        self.assertNotIn('vectors', data)

        path = self.store.write_export(os.path.join(self.tmp.name, "out", "export.json"))
        with open(path, encoding='utf-8') as f:
            self.assertEqual(len(json.load(f)['episodes']), 2)


class TestEntities(StoreTestCase):

    def test_aliases_find_the_same_entity(self):
        marta = self.store.upsert_entity("Marta", "person", ["my sister", "sis"])
        again = self.store.upsert_entity("my sister", "person", ["Marty"])
        self.assertEqual(marta, again)
        self.assertEqual(set(self.store.entities()[marta].aliases), {"marta", "my sister", "sis", "marty"})
        self.assertEqual(self.store.find_entities(["Marty"]), [marta])

    def test_same_name_other_type_prefers_the_type(self):
        city = self.store.upsert_entity("Paris", "place")
        self.assertEqual(self.store.find_entities(["paris"], "place"), [city])
        self.assertEqual(self.store.upsert_entity("Paris", "place"), city)

    def test_unusable_names(self):
        self.assertIsNone(self.store.upsert_entity("", "person"))
        self.assertIsNone(self.store.upsert_entity("she", "person"))
        marta = self.store.upsert_entity("Marta", "person", ["she", "her", "x"])
        self.assertEqual(self.store.entities()[marta].aliases, ["marta"])

    def test_match_aliases(self):
        marta = self.store.upsert_entity("Marta", "person", ["my sister"])
        lisbon = self.store.upsert_entity("Lisbon", "place")
        found = match_aliases("My sister's flat in Lisbon is tiny", self.store.alias_map())
        self.assertEqual(found, {marta: "my sister", lisbon: "lisbon"})
        self.assertEqual(match_aliases("nothing here", self.store.alias_map()), {})

    def test_normalise_alias(self):
        self.assertEqual(normalise_alias("  Marta’s   FLAT "), "marta flat")


class TestEdgesAndVectors(StoreTestCase):

    def test_co_occurs_weight_grows(self):
        self.store.add_edge("a", "b", CO_OCCURS, increment=True)
        self.store.add_edge("a", "b", CO_OCCURS, increment=True)
        self.store.add_edge("e1", "a", MENTIONS)
        self.assertEqual(self.store.edges(CO_OCCURS), [("a", "b", CO_OCCURS, 2.0)])
        self.store.delete_edges(MENTIONS, ["e1"])
        self.assertEqual(self.store.edges(MENTIONS), [])

    def test_vectors_by_model(self):
        v = np.arange(4, dtype=np.float32)
        self.store.save_vectors("m1", [("a", "fact", "h1", v), ("b", "episode", "h2", v)])
        self.store.save_vectors("m2", [("a", "fact", "h1", v)])
        self.store.save_vectors("m1", [("a", "fact", "h3", v)], keep=["a"])
        loaded = self.store.load_vectors("m1")
        self.assertEqual(list(loaded), ["a"])
        self.assertEqual(loaded["a"][0], "h3")
        np.testing.assert_array_equal(loaded["a"][1], v)
        self.assertEqual(list(self.store.load_vectors("m2")), ["a"])

    def test_clear(self):
        self.store.import_json(self.write_old_file())
        self.store.upsert_entity("Marta", "person")
        self.store.clear()
        self.assertTrue(self.store.is_empty())
        self.assertEqual(self.store.entities(), {})


class TestStrength(unittest.TestCase):

    def test_strength_fades_with_time(self):
        now = datetime(2026, 12, 1)
        self.assertAlmostEqual(strength(0.8, now.isoformat(), 30, now), 0.8)
        month_ago = (now - timedelta(days=30)).isoformat()
        self.assertAlmostEqual(strength(0.8, month_ago, 30, now), 0.8 / 2.718281828, places=4)
        self.assertEqual(strength(0.6, None, 30, now), 0.6)
        self.assertAlmostEqual(strength(0.5, "2026-11-30T00:00:00+00:00", 1, now), 0.5 * 2.718281828 ** -1, 1)


class TestCommandLineTools(StoreTestCase):

    def run_main(self, module, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = module.main(list(argv))
        return code, out.getvalue()

    def test_import_and_export(self):
        self.store.close()
        path = self.write_old_file()
        code, out = self.run_main(import_memory, path, "--db", self.db_path)
        self.assertEqual(code, 0)
        self.assertIn("2 active facts", out)
        self.assertIn("1 facts brought back", out)

        export_path = os.path.join(self.tmp.name, "export.json")
        code, out = self.run_main(export_memory, export_path, "--db", self.db_path)
        self.assertEqual(code, 0)
        with open(export_path, encoding='utf-8') as f:
            self.assertEqual(len(json.load(f)['facts']), 3)

        code, out = self.run_main(export_memory, "--stats", "--db", self.db_path)
        self.assertEqual(json.loads(out[out.index("{"):])['episode'], 2)

    def test_dry_run_changes_nothing(self):
        # A row still in the WAL file must reach the dry-run copy too
        self.store.import_json(self.write_old_file({"memories": OLD_FILE["memories"][:1]}))
        code, out = self.run_main(import_memory, self.write_old_file(), "--db", self.db_path, "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("Would import", out)
        self.assertIn("2 skipped", out)  # f1, already there, and the merged-away summary
        self.assertIn("would hold 4 facts", out)
        self.assertEqual(self.store.counts()['fact'], 1)

    def test_missing_files(self):
        self.store.close()
        code, out = self.run_main(import_memory, os.path.join(self.tmp.name, "nope.json"), "--db", self.db_path)
        self.assertEqual(code, 1)
        code, out = self.run_main(export_memory, "--db", os.path.join(self.tmp.name, "nope.db"))
        self.assertEqual(code, 1)


if __name__ == '__main__':
    unittest.main()
