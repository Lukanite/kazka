"""
Tests for the offline recall evaluation (utils/recall_eval.py).

The pipeline runs with the bag-of-words test embedder, so it needs no
model. The real MiniLM run is skipped unless the model files are present
(they download on first use of conversation search or recall).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests  # noqa: F401,E402  (isolates settings first)
from core.config import config  # noqa: E402
from tests.test_recall import WordEmbedder, settings  # noqa: E402
from utils import recall_eval  # noqa: E402


class TestEvalSet(unittest.TestCase):

    def test_every_expected_key_is_a_memory(self):
        _, memories, questions, null_turns = recall_eval.load_set(recall_eval.DEFAULT_SET)
        self.assertGreaterEqual(len(questions), 50)
        self.assertGreaterEqual(len(null_turns), 10)
        for q in questions:
            self.assertTrue(q["expect"], q["turn"])
            for key in q["expect"]:
                self.assertIn(key, memories, q["turn"])

    def test_caps_leave_some_answers_archived(self):
        _, memories, questions, _ = recall_eval.load_set(recall_eval.DEFAULT_SET)
        active, archived, bank = recall_eval.apply_caps(memories)
        self.assertTrue(archived)
        bank_ids = {m.id for m in bank}
        outside = [q for q in questions if not set(q["expect"]) & bank_ids]
        self.assertGreater(len(outside), 10, "the set should test memories pushed out of the bank")


class TestPipeline(unittest.TestCase):

    def test_runs_end_to_end_with_a_fake_embedder(self):
        result = recall_eval.evaluate(settings=settings(min_score=0.2), embedder=WordEmbedder())
        for key in ("today_answer_in_context", "recall_answer_in_context",
                    "index_recall_at_5", "null_turns_silent"):
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)
        # Recall only ever adds to what the bank already answers
        self.assertGreaterEqual(result["recall_answer_in_context"], result["today_answer_in_context"])
        self.assertEqual(len(result["rows"]), result["questions"])


MODEL_PRESENT = (os.path.exists(config.conversation_search.model_path)
                 and os.path.exists(config.conversation_search.tokenizer_path))


@unittest.skipUnless(MODEL_PRESENT, "MiniLM model files not downloaded")
class TestWithMiniLM(unittest.TestCase):

    def test_recall_beats_todays_design(self):
        result = recall_eval.evaluate()
        self.assertGreater(result["recall_answer_in_context"], result["today_answer_in_context"])


if __name__ == '__main__':
    unittest.main()
