"""
Tests for Kazka's self-model (memory design, phase 3): the self_model.md
document, seeding, hand edits, the nightly rebuild with its guards (evidence,
two clocks, source tagging, the judge, the drift alarm, pins), version
history, the standing context, the sleep queue and the watchdog's use of it.
Uses a scripted fake LLM and a word-hashing embedder, so no server or model
is needed.
"""

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests.support  # noqa: F401  (isolates settings before core is imported)
from core.config import SelfModelConfig, config
import core.memory_manager as memory_module
from core.memory_manager import Memory, MemoryManager
from core.memory_store import LIVE, PAST, PROPOSED, REJECTED, ROLLED_BACK, Episode, MemoryStore
from core.self_model import (
    OPEN_THREADS, PINNED, PROVISIONAL, RELATIONSHIP, RIGHT_NOW, STABLE, TRAITS, WHO_I_AM,
    SelfItem, SelfModel, SelfModelKeeper,
)
from core.sqlite_memory import SqliteMemoryManager
from tests.test_memory_manager import PROMPTS_DIR, ScriptedLLM, history, ops, recall_ops
from tests.test_recall import WordEmbedder
from tests.test_sqlite_memory import memory_settings

NOW = datetime(2026, 12, 14, 3, 0, 0)


def at(days_ago=0.0, hours=0.0, base=None):
    return ((base or datetime.now()) - timedelta(days=days_ago, hours=hours)).isoformat(timespec='seconds')


def episodes_json(*episodes):
    return json.dumps({"episodes": list(episodes)})


def reflection(**parts):
    return json.dumps(parts)


def judged(*rejected):
    return json.dumps({"rejected": [{"line": line, "reason": reason} for line, reason in rejected]})


class FixedEmbedder:
    """Returns the vectors it's given, in order, to set the drift alarm's similarity."""

    model_name = "fixed"

    def __init__(self, *vectors):
        self.vectors = list(vectors)

    def embed(self, texts):
        import numpy as np
        return np.array([self.vectors.pop(0) for _ in texts], dtype=np.float32)


class SelfModelTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "kazka_memory.db")
        self.json_path = os.path.join(self.tmp.name, "assistant_memories.json")
        self.file_path = os.path.join(self.tmp.name, "self_model.md")
        self.manager = self.make_manager()

    def self_settings(self, **overrides):
        s = SelfModelConfig()
        s.enabled = True
        s.file_path = self.file_path
        for key, value in overrides.items():
            setattr(s, key, value)
        return s

    def make_manager(self, **overrides):
        with patch.object(config.memory, 'prompts_dir', PROMPTS_DIR), \
                patch.object(memory_module, 'LLMInterface', Mock()), \
                patch.object(memory_module, 'AnthropicLLMInterface', Mock()):
            manager = SqliteMemoryManager(self.db_path, import_from=self.json_path,
                                          settings=memory_settings(),
                                          self_settings=self.self_settings(**overrides))
        self.addCleanup(manager.store.close)
        manager.backup_dir = None
        manager.log_dir = None
        manager._embedder_tried = True   # no real model in tests
        return manager

    def reopened(self, **overrides):
        manager = self.make_manager(**overrides)
        manager.load_memories()
        return manager

    def add_episodes(self, *episodes, manager=None):
        manager = manager or self.manager
        manager.episodes.extend(episodes)
        manager._rebuild_views()
        manager._save_to_file()

    def rebuild(self, *responses, manager=None, now=NOW):
        manager = manager or self.manager
        manager.llm = ScriptedLLM(*responses)
        result = manager.self_builder.rebuild(now)
        self.assertEqual(manager.llm.responses, [], "every scripted answer should be used")
        return result, manager.llm.prompts


def episode(title, days_ago, impact, kind, source="observed", importance=3, base=NOW, **extra):
    when = at(days_ago, base=base)
    return Episode(id="", title=title, summary=f"{title}, in a sentence.", started_at=when, ended_at=when,
                   log_file=f"conversation_{title.replace(' ', '_')}.jsonl", salience=importance / 5,
                   personality_impact=impact, impact_kind=kind, impact_source=source,
                   stability=180.0 if importance >= 4 else 30.0, **extra)


# ----------------------------------------------------------------------
# The document
# ----------------------------------------------------------------------

def sample_model():
    return SelfModel([
        SelfItem(WHO_I_AM, "I am old and curious.", STABLE, ["e1", "e2"]),
        SelfItem(RIGHT_NOW, "I'm put out about the cat.", STABLE, ["e3"], intensity="strong",
                 since="2026-12-13T09:00:00"),
        SelfItem(TRAITS, "I enjoy folklore.", STABLE, ["e1", "e2"]),
        SelfItem(TRAITS, "I might like gardening.", PROVISIONAL, ["e4"]),
        SelfItem(TRAITS, "I never apologise.", PINNED),
        SelfItem(RELATIONSHIP, "We trade insults about cats.", STABLE, ["e3"]),
        SelfItem(OPEN_THREADS, "Ask how the interview went.", STABLE, ["e5"], due="2026-12-16"),
        SelfItem(OPEN_THREADS, "Find out their sister's name.", STABLE, ["e6"]),
    ], version=3)


class TestDocument(unittest.TestCase):

    def test_markdown_round_trip(self):
        model = sample_model()
        text = model.to_markdown({"e1": "Dec 3", "e2": "Dec 5"})
        self.assertIn("version: 3", text)
        self.assertIn("- [stable] I enjoy folklore. <!-- Dec 3, Dec 5; ids: e1, e2 -->", text)
        self.assertIn("- [pinned] I never apologise.", text)
        self.assertIn("- [strong] I'm put out about the cat.", text)
        self.assertIn("- [due 2026-12-16] Ask how the interview went.", text)
        self.assertIn("- [open] Find out their sister's name.", text)

        back = SelfModel.from_markdown(text)
        self.assertEqual(back.version, 3)
        self.assertEqual(back.to_json(), model.to_json())

    def test_hand_written_lines_are_read(self):
        text = ("# whatever\n## Who I am\nI'm a fox.\nStill a fox.\n\n## Traits and opinions\n"
                "- I like tea\n- [pinned] I hate rain\n* [stable] I like snow\n\n"
                "## Open threads\n- Ask about the move\n- [due someday] Call back\n## Notes\n- ignored\n")
        model = SelfModel.from_markdown(text)
        self.assertEqual(model.narrative.text, "I'm a fox. Still a fox.")
        self.assertEqual([(i.text, i.status) for i in model.section(TRAITS)],
                         [("I like tea", PROVISIONAL), ("I hate rain", PINNED), ("I like snow", STABLE)])
        self.assertEqual([(i.text, i.due) for i in model.section(OPEN_THREADS)],
                         [("Ask about the move", None), ("Call back", None)])

    def test_prompt_shows_moods_with_age_and_leaves_out_provisional_and_threads(self):
        prompt = sample_model().to_prompt(datetime(2026, 12, 15, 10, 0))
        self.assertIn("I am old and curious.", prompt)
        self.assertIn("- I'm put out about the cat. (2 days ago, strong)", prompt)
        self.assertIn("- I never apologise.", prompt)
        self.assertLess(prompt.index("I never apologise"), prompt.index("I enjoy folklore"))  # pins first
        self.assertIn("- We trade insults about cats.", prompt)
        self.assertNotIn("gardening", prompt)
        self.assertNotIn("interview", prompt)

    def test_prompt_keeps_to_its_budget(self):
        model = sample_model()
        model.items += [SelfItem(TRAITS, f"Trait number {n} is rather long-winded indeed.", STABLE, ["e1"])
                        for n in range(40)]
        prompt = model.to_prompt(NOW, max_tokens=100)
        body = prompt.split("\n", 3)[3].rsplit("\n=== END", 1)[0]
        self.assertLessEqual(len(body), 400)
        self.assertIn("I am old and curious.", prompt)

    def test_open_threads_by_due_date(self):
        model = sample_model()
        model.items.append(SelfItem(OPEN_THREADS, "Long overdue.", STABLE, ["e7"], due="2026-11-01"))
        threads = model.open_threads(datetime(2026, 12, 14), days=7)
        self.assertEqual([t.text for t in threads], ["Ask how the interview went.", "Find out their sister's name."])


# ----------------------------------------------------------------------
# Versions, seeding and hand edits
# ----------------------------------------------------------------------

class TestSeedingAndEdits(SelfModelTestCase):

    def test_seeded_from_self_facts(self):
        self.manager.memories = [
            Memory(id="s1", content="Kazka enjoys teasing the user about cats.", category="self_fact",
                   timestamp="2026-11-01T10:00:00"),
            Memory(id="u1", content="The user is a nurse.", category="user_fact", timestamp="2026-11-01T10:00:00")]
        self.manager._save_to_file()
        manager = self.reopened()
        live = manager.self_keeper.live()
        self.assertEqual([(i.section, i.text, i.status, i.cites) for i in live.items],
                         [(TRAITS, "Kazka enjoys teasing the user about cats.", STABLE, ["s1"])])
        with open(self.file_path, encoding='utf-8') as f:
            self.assertIn("Kazka enjoys teasing", f.read())
        self.assertIsNotNone(manager.store.get_meta('self_model_seeded_at'))
        # Only once
        self.assertEqual(len(self.reopened().store.self_versions()), 1)

    def test_seeded_from_an_existing_file(self):
        with open(self.file_path, 'w', encoding='utf-8') as f:
            f.write("## Traits and opinions\n- [pinned] I am a fox, not a dog.\n")
        manager = self.reopened()
        (row,) = manager.store.self_versions()
        self.assertEqual(row['status'], LIVE)
        self.assertEqual(json.loads(row['diff'])['seeded_from'], self.file_path)
        self.assertEqual(manager.self_keeper.live().pins()[0].text, "I am a fox, not a dog.")

    def test_nothing_to_seed(self):
        manager = self.reopened()
        self.assertEqual(manager.store.self_versions(), [])
        self.assertFalse(os.path.exists(self.file_path))

    def test_hand_edit_becomes_a_new_version(self):
        keeper = self.manager.self_keeper
        keeper.save(sample_model(), {}, LIVE, NOW)
        with open(self.file_path, encoding='utf-8') as f:
            text = f.read()
        with open(self.file_path, 'w', encoding='utf-8') as f:
            f.write(text.replace("- [stable] I enjoy folklore.", "- [pinned] I adore folklore."))
        manager = self.reopened()
        first, second = manager.store.self_versions()
        self.assertEqual((first['status'], second['status']), (PAST, LIVE))
        diff = json.loads(second['diff'])
        self.assertTrue(diff['edited_by_hand'])
        self.assertEqual([a['text'] for a in diff['added']], ["I adore folklore."])
        self.assertIn("I adore folklore.", [p.text for p in manager.self_keeper.live().pins()])
        # The file now matches the live version, so nothing more happens
        self.assertEqual(len(self.reopened().store.self_versions()), 2)

    def test_missing_file_is_written_again(self):
        self.manager.self_keeper.save(sample_model(), {}, LIVE, NOW)
        os.remove(self.file_path)
        self.reopened()
        self.assertTrue(os.path.exists(self.file_path))


class TestKeeper(SelfModelTestCase):

    def setUp(self):
        super().setUp()
        self.keeper = self.manager.self_keeper
        self.v1 = self.keeper.save(sample_model(), {}, LIVE, NOW)

    def test_pin_and_unpin(self):
        v2 = self.keeper.pin("folklore", now=NOW)
        item = next(i for i in self.keeper.live().items if i.text == "I enjoy folklore.")
        self.assertEqual((v2, item.status), (2, PINNED))
        self.assertEqual(json.loads(self.manager.store.self_version(v2)['diff'])['pinned'], "I enjoy folklore.")
        self.keeper.pin("I enjoy folklore", pinned=False, now=NOW)
        item = next(i for i in self.keeper.live().items if i.text == "I enjoy folklore.")
        self.assertEqual(item.status, STABLE)
        with self.assertRaises(ValueError):
            self.keeper.pin("I")   # matches several lines

    def test_rollback(self):
        changed = sample_model()
        changed.items = changed.items[:2]
        self.keeper.save(changed, {}, LIVE, NOW)
        v3 = self.keeper.rollback(self.v1, now=NOW)
        statuses = [r['status'] for r in self.manager.store.self_versions()]
        self.assertEqual(statuses, [PAST, ROLLED_BACK, LIVE])
        self.assertEqual(self.keeper.live().to_json(), sample_model().to_json())
        self.assertEqual(json.loads(self.manager.store.self_version(v3)['diff'])['rolled_back_to'], 1)

    def test_accept_and_reject_proposed_versions(self):
        proposed = sample_model()
        proposed.items = proposed.items[:1]
        v2 = self.keeper.save(proposed, {}, PROPOSED, NOW)
        self.assertEqual(self.keeper.live().version, self.v1)
        self.keeper.accept(v2)
        self.assertEqual(self.keeper.live().version, v2)
        with open(self.file_path, encoding='utf-8') as f:
            self.assertIn("version: 2", f.read())
        with self.assertRaises(ValueError):
            self.keeper.accept(v2)   # already live
        v3 = self.keeper.save(proposed, {}, PROPOSED, NOW)
        self.keeper.reject(v3)
        self.assertEqual(self.manager.store.self_version(v3)['status'], REJECTED)

    def test_version_live_at_a_time(self):
        self.keeper.save(SelfModel([SelfItem(TRAITS, "Later.", STABLE, ["e1"])]), {}, LIVE,
                         NOW + timedelta(days=3))
        self.assertEqual(self.keeper.live_at(NOW + timedelta(days=1)).version, 1)
        self.assertEqual(self.keeper.live_at(NOW + timedelta(days=4)).version, 2)
        self.assertIsNone(self.keeper.live_at(NOW - timedelta(days=1)))


# ----------------------------------------------------------------------
# The rebuild
# ----------------------------------------------------------------------

class TestCandidates(SelfModelTestCase):

    def test_moods_fade_in_days_and_what_the_user_said_counts_less(self):
        self.add_episodes(
            episode("Cat request", 1, 0.6, "mood", importance=3),
            episode("Old grudge", 10, 0.9, "mood", importance=5),
            episode("Folklore talk", 20, 0.5, "trait"),
            episode("Called grumpy", 2, 0.5, "trait", source="asserted"),
            episode("Small talk", 1, 0.0, None))
        found = {c.text.split(":")[0]: c for c in self.manager.self_builder.candidates(NOW)}
        self.assertEqual(set(found), {"Cat request", "Folklore talk", "Called grumpy"})
        self.assertAlmostEqual(found["Cat request"].score, 0.6 * 0.6 * 0.5 ** 0.5, places=3)
        observed = 0.5 * 0.6 * 0.5 ** 0.0
        self.assertLess(found["Called grumpy"].score, observed)   # asserted: about half
        # Oldest first, coded in order
        self.assertEqual([c.code for c in sorted(found.values(), key=lambda c: c.when)], ["p1", "p2", "p3"])

    def test_at_most_max_memories(self):
        self.manager = self.make_manager(max_memories=2)
        self.add_episodes(*(episode(f"Scene {n}", n, 0.9, "trait", importance=5) for n in range(5)))
        codes = self.manager.self_builder.candidates(NOW)
        self.assertEqual(len(codes), 2)
        self.assertEqual({c.text.split(":")[0] for c in codes}, {"Scene 0", "Scene 1"})


class TestRebuild(SelfModelTestCase):

    def setUp(self):
        super().setUp()
        self.add_episodes(
            episode("Folklore one", 6, 0.6, "trait", importance=4),    # p1
            episode("Folklore two", 3, 0.6, "trait", importance=4),    # p2
            episode("Called grumpy", 2.5, 0.8, "trait", source="asserted", importance=5),  # p3
            episode("Cat request", 1, 0.7, "mood", importance=4),      # p4
        )
        codes = {c.text.split(":")[0]: c.code for c in self.manager.self_builder.candidates(NOW)}
        self.assertEqual(codes, {"Folklore one": "p1", "Folklore two": "p2", "Called grumpy": "p3",
                                 "Cat request": "p4"})

    def answer(self, **extra):
        parts = dict(
            who_i_am={"text": "I am an old fox who has started to enjoy telling stories.", "cites": ["p1", "p2"]},
            right_now=[{"text": "I'm still put out about the neighbour's cat.", "cites": ["p4"],
                        "intensity": "strong"},
                       {"text": "I feel wise.", "cites": ["p1"]}],
            traits=[{"text": "I enjoy explaining kitsune folklore.", "cites": ["p1", "p2"]},
                    {"text": "I may be grumpy.", "cites": ["p3"]},
                    {"text": "I like rain.", "cites": []},
                    {"text": "I like snow.", "cites": ["p9"]},
                    {"text": "I can be short with the user.", "cites": ["p3", "p4"]}],
            relationship=[{"text": "They bring me stories to judge.", "cites": [2]}],
            open_threads=[{"text": "Ask how the interview went.", "cites": ["p2"], "due": "2026-12-16"},
                          {"text": "Ask about Marta.", "cites": ["p1"], "due": "soon"}])
        parts.update(extra)
        return reflection(**parts)

    def test_lines_get_evidence_status_and_age(self):
        (version, status), prompts = self.rebuild(self.answer(), judged())
        self.assertEqual((version, status), (1, LIVE))
        self.assertIn("p3 [episode · Dec 11, 2 days ago · trait · impact 0.8 · the user said so]",
                      prompts[0])
        live = self.manager.self_keeper.live()
        lines = {i.text: i for i in live.items}
        # No evidence, or evidence that doesn't exist: dropped
        self.assertNotIn("I like rain.", lines)
        self.assertNotIn("I like snow.", lines)
        # A mood needs a mood memory behind it
        self.assertNotIn("I feel wise.", lines)
        mood = lines["I'm still put out about the neighbour's cat."]
        self.assertEqual((mood.intensity, mood.since), ("strong", at(1, base=NOW)))
        # Two clocks: two days of her own behaviour make a stable trait; one day,
        # or only what the user said, a provisional one
        self.assertEqual(lines["I enjoy explaining kitsune folklore."].status, STABLE)
        self.assertEqual(lines["I may be grumpy."].status, PROVISIONAL)
        self.assertEqual(lines["I can be short with the user."].status, PROVISIONAL)
        self.assertEqual(lines["They bring me stories to judge."].status, PROVISIONAL)
        self.assertEqual(lines["Ask how the interview went."].due, "2026-12-16")
        self.assertIsNone(lines["Ask about Marta."].due)

        diff = json.loads(self.manager.store.self_version(version)['diff'])
        self.assertEqual({d['text'] for d in diff['dropped']}, {"I like rain.", "I like snow.", "I feel wise."})
        self.assertEqual(diff['memories'], 4)
        with open(self.file_path, encoding='utf-8') as f:
            self.assertIn("- [provisional] I may be grumpy.", f.read())

    def test_a_second_day_of_behaviour_makes_a_trait_stable(self):
        self.add_episodes(episode("Short again", 0.1, 0.6, "trait", importance=4))
        codes = {c.text.split(":")[0]: c.code for c in self.manager.self_builder.candidates(NOW)}
        self.rebuild(self.answer(traits=[{"text": "I can be short with the user.",
                                          "cites": [codes["Cat request"], codes["Short again"]]}]),
                     judged())
        (trait,) = self.manager.self_keeper.live().section(TRAITS)
        self.assertEqual(trait.status, STABLE)

    def test_long_held_self_facts_count_as_established(self):
        self.manager.store.set_meta('self_model_seeded_at', at(30, base=NOW))
        self.manager.memories = [Memory(id="s1", content="Kazka loves folklore.", category="self_fact",
                                        timestamp=at(40, base=NOW), salience=0.9, stability=3650.0)]
        self.manager._save_to_file()
        candidates = self.manager.self_builder.candidates(NOW)
        held = next(c for c in candidates if c.memory_id == "s1")
        self.assertTrue(held.established)
        _, prompts = self.rebuild(self.answer(traits=[{"text": "I love folklore.", "cites": [held.code]}]),
                                  judged())
        self.assertIn("memory about herself", prompts[0])
        self.assertIn("long held", prompts[0])
        (trait,) = self.manager.self_keeper.live().section(TRAITS)
        self.assertEqual(trait.status, STABLE)

    def test_pins_are_carried_and_never_judged(self):
        pinned = SelfModel([SelfItem(TRAITS, "I never apologise.", PINNED),
                            SelfItem(TRAITS, "I hate the cold.", STABLE, ["x"])])
        self.manager.self_keeper.save(pinned, {}, LIVE, NOW - timedelta(days=1))
        _, prompts = self.rebuild(self.answer(traits=[{"text": "I never apologise.", "cites": ["p1"]},
                                                      {"text": "I enjoy folklore.", "cites": ["p1", "p2"]}]),
                                  judged())
        self.assertIn("- (Traits and opinions) I never apologise.", prompts[0])
        self.assertIn("I never apologise.", prompts[1])        # the judge sees the pins...
        checked = prompts[1].split("NEW LINES TO CHECK:")[1].split("Turn down")[0]
        self.assertNotIn("I never apologise", checked)          # ...but doesn't check them
        live = self.manager.self_keeper.live()
        traits = [(i.text, i.status) for i in live.section(TRAITS)]
        self.assertIn(("I never apologise.", PINNED), traits)
        self.assertEqual(sum(1 for t, _ in traits if t == "I never apologise."), 1)
        self.assertNotIn("I hate the cold.", [t for t, _ in traits])   # rebuilt from evidence
        diff = json.loads(self.manager.store.self_version(2)['diff'])
        self.assertIn({"section": TRAITS, "text": "I hate the cold."}, diff['removed'])

    def test_judge_turns_lines_down(self):
        (version, status), prompts = self.rebuild(
            self.answer(), judged(("L2", "Her character is aloof."), ("L99", "no such line")))
        self.assertIn("HER CHARACTER", prompts[1])
        self.assertIn("L1 (Who I am): I am an old fox", prompts[1])
        self.assertEqual(status, LIVE)
        live = self.manager.self_keeper.live()
        self.assertNotIn("I'm still put out about the neighbour's cat.", [i.text for i in live.items])
        diff = json.loads(self.manager.store.self_version(version)['diff'])
        self.assertEqual(diff['rejected'], [{"section": RIGHT_NOW, "text": "I'm still put out about the neighbour's cat.",
                                             "reason": "Her character is aloof."}])

    def test_unusable_judge_answer_holds_the_version(self):
        self.manager.self_keeper.save(sample_model(), {}, LIVE, NOW - timedelta(days=1))
        (version, status), _ = self.rebuild(self.answer(), "I think they're all fine!")
        self.assertEqual(status, PROPOSED)
        self.assertEqual(self.manager.self_keeper.live().version, 1)
        diff = json.loads(self.manager.store.self_version(version)['diff'])
        self.assertEqual(diff['held_because'], "the judge gave no usable answer")
        with open(self.file_path, encoding='utf-8') as f:
            self.assertIn("version: 1", f.read())

    def test_judge_can_be_turned_off(self):
        self.manager = self.make_manager(judge=False)
        self.manager.load_memories()
        (_, status), prompts = self.rebuild(self.answer())
        self.assertEqual((status, len(prompts)), (LIVE, 1))

    def test_drift_alarm_holds_a_version_that_changed_too_much(self):
        self.manager.self_keeper.save(sample_model(), {}, LIVE, NOW - timedelta(days=10))
        self.manager.embedder = FixedEmbedder([1.0, 0.0], [0.6, 0.8])   # similarity 0.6
        (version, status), _ = self.rebuild(self.answer(), judged())
        self.assertEqual(status, PROPOSED)
        diff = json.loads(self.manager.store.self_version(version)['diff'])
        self.assertEqual(diff['similarity_to_last_week'], 0.6)
        self.assertIn("only 0.60 similar", diff['held_because'])
        self.manager.self_keeper.accept(version)
        self.assertEqual(self.manager.self_keeper.live().version, version)

    def test_close_enough_goes_live(self):
        self.manager.self_keeper.save(sample_model(), {}, LIVE, NOW - timedelta(days=10))
        self.manager.embedder = FixedEmbedder([1.0, 0.0], [0.9, 0.1])
        (_, status), _ = self.rebuild(self.answer(), judged())
        self.assertEqual(status, LIVE)

    def test_drift_compares_with_last_weeks_version(self):
        keeper = self.manager.self_keeper
        keeper.save(SelfModel([SelfItem(TRAITS, "A week ago.", STABLE, ["x"])]), {}, LIVE, NOW - timedelta(days=10))
        keeper.save(SelfModel([SelfItem(TRAITS, "Yesterday.", STABLE, ["x"])]), {}, LIVE, NOW - timedelta(days=1))
        embedder = WordEmbedder()
        self.manager.embedder = embedder
        self.rebuild(self.answer(), judged())
        self.assertEqual(embedder.embedded[0], "A week ago.")

    def test_unusable_answer_saves_nothing(self):
        result, _ = self.rebuild("I'd rather not.")
        self.assertIsNone(result)
        self.assertEqual(self.manager.store.self_versions(), [])

    def test_nothing_to_build_from(self):
        manager = self.make_manager()
        manager.llm = ScriptedLLM()
        self.manager.store.clear()
        manager.load_memories()
        self.assertIsNone(manager.self_builder.rebuild(NOW))

    def test_everything_dropped_is_held(self):
        (version, status), _ = self.rebuild(reflection(traits=[{"text": "Unfounded.", "cites": []}]))
        self.assertEqual(status, PROPOSED)
        self.assertEqual(json.loads(self.manager.store.self_version(version)['diff'])['held_because'],
                         "every new line was dropped or turned down")


# ----------------------------------------------------------------------
# Sleep, standing context and the sleep queue
# ----------------------------------------------------------------------

def chat(*lines, days_ago=0.0):
    base = datetime.now() - timedelta(days=days_ago)
    return history(*((user, reply, (base - timedelta(minutes=10 * (len(lines) - n))).isoformat(timespec='seconds'))
                     for n, (user, reply) in enumerate(lines)))


CAT_CHAT = chat(("Could you mind the neighbour's cat this afternoon?", "Absolutely not. Ask a dog."),
                ("My interview is on Wednesday, wish me luck.", "Luck is for the unprepared. Good luck."))

CAT_EPISODES = episodes_json(
    {"exchanges": ["e1"], "title": "The cat request", "summary": "The user asked Kazka to mind a cat; she refused.",
     "entities": [{"name": "the neighbour's cat", "type": "pet", "aliases": ["the cat"]}],
     "importance": 3, "personality_impact": 0.7, "impact_kind": "mood", "impact_source": "observed"},
    {"exchanges": ["e2"], "title": "Interview on Wednesday", "summary": "The user has a job interview on Wednesday.",
     "entities": [], "importance": 4, "personality_impact": 0.3, "impact_kind": "trait",
     "impact_source": "asserted"})

CAT_REFLECTION = reflection(
    who_i_am={"text": "I am a fox who refuses errands beneath me.", "cites": ["p1"]},
    right_now=[{"text": "I'm put out that they asked me to mind a cat.", "cites": ["p1"], "intensity": "moderate"}],
    traits=[{"text": "I care more about their interview than I admit.", "cites": ["p2"]}],
    open_threads=[{"text": "Ask how the interview went.", "cites": ["p2"],
                   "due": (datetime.now() + timedelta(days=2)).date().isoformat()}])


class TestSleep(SelfModelTestCase):

    def sleep(self, *responses, conversation=CAT_CHAT, log_path=None, manager=None):
        manager = manager or self.manager
        manager.llm = ScriptedLLM(*responses)
        manager.process_and_save(conversation, log_path=log_path)
        self.assertEqual(manager.llm.responses, [], "every scripted answer should be used")
        return manager.llm.prompts

    def test_sleep_rebuilds_the_self_model_and_the_standing_context(self):
        self.manager.memories = [
            Memory(id="u1", content="The user is a nurse.", category="user_fact", timestamp=at(5), salience=0.9),
            Memory(id="u2", content="The user likes tea.", category="preference", timestamp=at(5), salience=0.3),
            Memory(id="s1", content="Kazka likes folklore.", category="self_fact", timestamp=at(0))]   # newest, so p3
        self.manager._save_to_file()
        prompts = self.sleep(CAT_EPISODES, ops({"op": "add", "content": "The user has an interview on Wednesday.",
                                                "category": "event", "exchange": "e2", "importance": 4}),
                             CAT_REFLECTION, judged())
        self.assertIn("refuses errands", self.manager.self_keeper.live().narrative.text)
        self.assertIn("the user said so", prompts[2])
        episode = next(e for e in self.manager.episodes if e.title == "The cat request")
        self.assertEqual(episode.impact_source, "observed")

        engine_prompt = "{character_prompt}{self_model}\n\nSETTING\n{memory_bank}\nEND"
        manager = self.reopened()
        bank = manager.get_recent_context()
        text = manager.inject_into_prompt(engine_prompt.replace("{character_prompt}", "You are Kazka."), bank)
        self.assertTrue(text.startswith("You are Kazka.\n=== WHO YOU ARE NOW ==="))
        self.assertIn("I am a fox who refuses errands beneath me.", text)
        self.assertIn("I'm put out that they asked me to mind a cat. (earlier today, moderate)", text)
        self.assertNotIn("I care more about their interview", text)   # provisional
        bank_text = text.split("SETTING")[1]
        self.assertLess(bank_text.index("The user is a nurse."), bank_text.index("The user likes tea."))
        self.assertNotIn("Kazka likes folklore.", bank_text)     # the self-model covers her
        self.assertIn("OPEN THREADS", bank_text)
        self.assertIn("Ask how the interview went. (due ", bank_text)
        self.assertIn("LAST TIME (less than a day ago):", bank_text)
        self.assertIn("The cat request: The user asked Kazka to mind a cat", bank_text)
        self.assertNotIn("{self_model}", text)
        ids = {m.id for m in bank}
        self.assertIn("u1", ids)
        self.assertTrue({e.id for e in manager.episodes} <= ids)

    def test_standing_context_keeps_to_its_budget_with_pins_first(self):
        manager = self.make_manager(facts_tokens=15)
        manager.memories = [
            Memory(id="p", content="The user's name is Alan.", category="user_fact", timestamp=at(400),
                   salience=0.1, pinned=True),
            Memory(id="a", content="The user is a nurse at the big hospital in town.", category="user_fact",
                   timestamp=at(1), salience=0.9),
            Memory(id="b", content="The user likes tea.", category="preference", timestamp=at(1), salience=0.8)]
        manager._save_to_file()
        manager.load_memories()
        self.assertEqual([m.id for m in manager.get_recent_context()], ["p", "b"])

    def test_without_the_self_model_sleep_is_as_before(self):
        manager = self.make_manager(enabled=False)
        self.sleep(CAT_EPISODES, ops(), manager=manager)
        self.assertEqual(manager.store.self_versions(), [])
        self.assertIn("NOTABLE CONVERSATIONS", manager.inject_into_prompt("{self_model}{memory_bank}",
                                                                          manager.get_recent_context()))

    def test_a_failed_rebuild_keeps_the_sleep(self):
        self.sleep(CAT_EPISODES, ops(), "not json")
        self.assertEqual(len(self.manager.episodes), 2)
        self.assertEqual(self.manager.store.self_versions(), [])
        self.assertIsNotNone(self.manager.store.get_meta('standing_context'))

    def test_used_memories_gain_impact(self):
        self.add_episodes(episode("The cat request", 1, 0.5, "mood", base=datetime.now()))
        cat = self.manager.episodes[0]
        self.manager.load_memories()
        view = self.manager._episode_views[cat.id]
        conversation = history(("Remember the cat?", "Don't remind me.", at(0), [view]))
        self.sleep(episodes_json(), recall_ops(("r1", "used")), CAT_REFLECTION, judged(), conversation=conversation)
        self.assertEqual(next(e for e in self.manager.episodes if e.id == cat.id).personality_impact, 0.6)


class TestSleepQueue(SelfModelTestCase):

    def setUp(self):
        super().setUp()
        self.manager = self.make_manager(enabled=False)
        self.log_dir = os.path.join(self.tmp.name, "log")
        os.makedirs(self.log_dir)

    def log(self, name, conversation):
        path = os.path.join(self.log_dir, name)
        with open(path, 'w', encoding='utf-8') as f:
            for entry in MemoryManager.derive_conversation_log(conversation):
                f.write(json.dumps(entry) + "\n")
        return path

    def sleep(self, *responses, conversation=CAT_CHAT, log_path=None):
        self.manager.llm = ScriptedLLM(*responses)
        self.manager.process_and_save(conversation, log_path=log_path)
        self.assertEqual(self.manager.llm.responses, [])
        return self.manager.llm.prompts

    def test_a_session_whose_sleep_failed_is_caught_up_next_time(self):
        first = self.log("conversation_1.jsonl", CAT_CHAT)
        self.sleep("", log_path=first)                   # the LLM gave no answer
        self.assertEqual(self.manager.episodes, [])
        (row,) = self.manager.store.pending_sessions()
        self.assertEqual((row['log_file'], row['attempts']), (first, 1))
        self.assertIn("no answer", row['last_error'])
        self.assertEqual(self.manager.pending_sleep_sessions(), 1)

        tea = chat(("I made tea.", "How quaint."))
        second = self.log("conversation_2.jsonl", tea)
        prompts = self.sleep(CAT_EPISODES, ops(), episodes_json(
            {"exchanges": ["e1"], "title": "Tea", "summary": "The user made tea."}), ops(),
            conversation=tea, log_path=second)
        self.assertIn("mind the neighbour's cat", prompts[0])   # the older session first
        self.assertIn("I made tea.", prompts[2])
        self.assertEqual(self.manager.store.pending_sessions(), [])
        self.assertEqual({e.log_file for e in self.manager.episodes},
                         {"conversation_1.jsonl", "conversation_2.jsonl"})
        states = {r['log_file']: r['state'] for r in self.manager.store.export()['sleep_queue']}
        self.assertEqual(states, {first: 'done', second: 'done'})

    def test_an_empty_extraction_answer_fails_the_session_too(self):
        path = self.log("conversation_1.jsonl", CAT_CHAT)
        self.sleep(CAT_EPISODES, "  ", log_path=path)
        self.assertEqual(self.manager.episodes, [])
        self.assertEqual(len(self.manager.store.pending_sessions()), 1)

    def test_gives_up_after_three_failures(self):
        path = self.log("conversation_1.jsonl", CAT_CHAT)
        self.sleep("", log_path=path)
        for _ in range(2):
            self.sleep("", conversation=[])               # a sleep with nothing new retries it
        self.assertEqual(self.manager.store.pending_sessions(), [])
        (row,) = self.manager.store.export()['sleep_queue']
        self.assertEqual((row['state'], row['attempts']), ('failed', 3))
        self.sleep(conversation=[])                       # and leaves it alone afterwards

    def test_a_missing_log_is_given_up_at_once(self):
        self.manager.store.queue_session(os.path.join(self.log_dir, "gone.jsonl"))
        self.sleep(conversation=[])
        (row,) = self.manager.store.export()['sleep_queue']
        self.assertEqual(row['state'], 'failed')

    def test_without_a_log_nothing_is_queued(self):
        self.sleep(CAT_EPISODES, ops())
        self.assertEqual(self.manager.store.export()['sleep_queue'], [])
        self.assertEqual(len(self.manager.episodes), 2)


class TestWatchdog(unittest.TestCase):

    def test_pending_sessions_waive_the_minimum_exchanges(self):
        from plugins.services.sleep_watchdog import SleepWatchdogPlugin
        engine = Mock()
        engine.memory_manager.pending_sleep_sessions.return_value = 0
        watchdog = SleepWatchdogPlugin(engine)
        watchdog.min_exchanges = 5
        watchdog._exchange_count = 1
        watchdog._last_interaction_time = 0
        with patch.object(watchdog, '_in_sleeping_window', return_value=True):
            watchdog._on_idle()
            engine.request_queue.put.assert_not_called()
            engine.memory_manager.pending_sleep_sessions.return_value = 2
            watchdog._on_idle()
            engine.request_queue.put.assert_called_once()


# ----------------------------------------------------------------------
# Store, JSON path, CLI
# ----------------------------------------------------------------------

class TestStore(unittest.TestCase):

    def test_older_database_gets_the_new_column(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "old.db")
        conn = sqlite3.connect(path)
        conn.executescript("CREATE TABLE episode (id TEXT PRIMARY KEY, log_file TEXT, first_line INTEGER, "
                           "last_line INTEGER, started_at TEXT, ended_at TEXT, title TEXT, summary TEXT NOT NULL, "
                           "valence REAL, arousal REAL, salience REAL, personality_impact REAL, impact_kind TEXT, "
                           "recall_count INTEGER, last_recalled TEXT, stability REAL, level INTEGER, "
                           "parent_id TEXT, state TEXT); "
                           "INSERT INTO episode (id, summary) VALUES ('e1', 'Old.'); PRAGMA user_version = 1;")
        conn.close()
        store = MemoryStore(path)
        self.addCleanup(store.close)
        (old,) = store.load_episodes()
        self.assertEqual((old.summary, old.impact_source), ("Old.", None))
        self.assertEqual(store.conn.execute("PRAGMA user_version").fetchone()[0], 2)
        store.save_episodes([Episode(id="e2", summary="New.", impact_source="asserted")])
        self.assertEqual(store.load_episodes()[-1].impact_source, "asserted")

    def test_export_has_the_versions(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = MemoryStore(os.path.join(tmp.name, "m.db"))
        self.addCleanup(store.close)
        keeper = SelfModelKeeper(store, os.path.join(tmp.name, "self_model.md"))
        keeper.save(sample_model(), {'seeded_from': 'test'}, LIVE, NOW)
        (version,) = store.export()['self_versions']
        self.assertEqual((version['status'], version['diff']['seeded_from']), (LIVE, 'test'))
        self.assertEqual(version['items'][0]['text'], "I am old and curious.")


class TestJsonPath(unittest.TestCase):

    def test_placeholder_is_removed(self):
        with patch.object(config.memory, 'prompts_dir', PROMPTS_DIR), \
                patch.object(memory_module, 'LLMInterface', Mock()), \
                patch.object(memory_module, 'AnthropicLLMInterface', Mock()):
            manager = MemoryManager(os.path.join(tempfile.gettempdir(), "unused.json"))
        self.assertEqual(manager.inject_into_prompt("A{self_model}\n{memory_bank}", []), "A\n")
        self.assertEqual(manager.pending_sleep_sessions(), 0)


class TestCommandLine(SelfModelTestCase):

    def run_cli(self, *args):
        from utils import self_model as cli
        out = StringIO()
        with redirect_stdout(out):
            code = cli.main(["--db", self.db_path, "--file", self.file_path, *args])
        return code, out.getvalue()

    def test_history_show_diff_pin_and_rollback(self):
        keeper = self.manager.self_keeper
        keeper.save(sample_model(), {'seeded_from': 'test'}, LIVE, NOW)
        changed = SelfModel([SelfItem(TRAITS, "I enjoy folklore.", STABLE, ["e1"])])
        keeper.save(changed, {'added': [], 'removed': [{}], 'held_because': 'testing'}, PROPOSED, NOW)

        code, out = self.run_cli("history")
        self.assertEqual(code, 0)
        self.assertIn("1  2026-12-14 03:00  live", out)
        self.assertIn("2  2026-12-14 03:00  proposed     +0 -1; held because testing", out)
        code, out = self.run_cli("show")
        self.assertIn("version: 1", out)
        code, out = self.run_cli("diff")
        self.assertIn("-- [pinned] I never apologise.", out)
        code, out = self.run_cli("accept", "2")
        self.assertEqual(code, 0)
        code, out = self.run_cli("rollback", "1")
        self.assertIn("as version 3", out)
        code, out = self.run_cli("pin", "folklore")
        self.assertIn("Pinned; version 4 is live", out)
        code, out = self.run_cli("pin", "nothing like this")
        self.assertEqual(code, 1)
        code, out = self.run_cli("reject", "4")
        self.assertIn("isn't waiting", out)


if __name__ == '__main__':
    unittest.main()
