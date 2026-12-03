"""
Tests for the time cues per-turn recall reads from the user's words
("last week", "in March", "yesterday"), and for the recall tool's 'when'.
"""

import os
import sys
import unittest
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests.support  # noqa: F401  (isolates settings before core is imported)
from core.time_cues import in_window, parse_time_window
from tools.memory_recall import parse_when

# A Thursday
NOW = datetime(2026, 12, 3, 15, 30)


def window(text, now=NOW):
    w = parse_time_window(text, now)
    return None if w is None else (w[0].strftime("%Y-%m-%d"), w[1].strftime("%Y-%m-%d"))


class TestParseTimeWindow(unittest.TestCase):

    def test_days(self):
        self.assertEqual(window("what did I say yesterday?"), ("2026-12-02", "2026-12-02"))
        self.assertEqual(window("last night we talked"), ("2026-12-02", "2026-12-02"))
        self.assertEqual(window("the day before yesterday"), ("2026-12-01", "2026-12-01"))
        self.assertEqual(window("earlier today"), ("2026-12-03", "2026-12-03"))

    def test_ago(self):
        self.assertEqual(window("three days ago"), ("2026-11-30", "2026-11-30"))
        self.assertEqual(window("2 days ago"), ("2026-12-01", "2026-12-01"))
        start, end = parse_time_window("a couple of weeks ago", NOW)
        self.assertTrue(start <= datetime(2026, 11, 19) <= end)
        start, end = parse_time_window("a few months ago", NOW)
        self.assertTrue(start <= datetime(2026, 9, 4) <= end)

    def test_weeks_and_months(self):
        self.assertEqual(window("last week"), ("2026-11-23", "2026-11-29"))
        self.assertEqual(window("this week"), ("2026-11-30", "2026-12-03"))
        self.assertEqual(window("last month"), ("2026-11-01", "2026-11-30"))
        self.assertEqual(window("last year"), ("2025-01-01", "2025-12-31"))
        self.assertEqual(window("last weekend"), ("2026-11-28", "2026-11-29"))

    def test_named_months_are_in_the_past(self):
        self.assertEqual(window("back in March"), ("2026-03-01", "2026-03-31"))
        self.assertEqual(window("in december"), ("2026-12-01", "2026-12-31"))
        self.assertEqual(window("last december"), ("2025-12-01", "2025-12-31"))
        # A month still to come means last year's
        self.assertEqual(window("in january"), ("2026-01-01", "2026-01-31"))

    def test_dates_and_weekdays(self):
        self.assertEqual(window("on March 3rd"), ("2026-03-03", "2026-03-03"))
        self.assertEqual(window("on dec 25"), ("2025-12-25", "2025-12-25"))
        self.assertEqual(window("on Monday"), ("2026-11-30", "2026-11-30"))
        self.assertEqual(window("last thursday"), ("2026-11-26", "2026-11-26"))

    def test_holidays(self):
        self.assertEqual(window("at christmas"), ("2025-12-20", "2025-12-27"))
        self.assertEqual(window("halloween party"), ("2026-10-29", "2026-10-31"))

    def test_may_is_only_a_month_after_on_or_in(self):
        self.assertIsNone(parse_time_window("you may 2 times ask", NOW))
        self.assertEqual(window("on may 2"), ("2026-05-02", "2026-05-02"))

    def test_no_cue(self):
        for text in ("", "Tell me about Marta", "I like the march of progress"):
            self.assertIsNone(parse_time_window(text, NOW), text)

    def test_in_window(self):
        w = parse_time_window("yesterday", NOW)
        self.assertTrue(in_window("2026-12-02T09:00:00", w))
        self.assertFalse(in_window("2026-12-03T09:00:00", w))
        self.assertFalse(in_window(None, w))
        self.assertFalse(in_window("not a time", w))


class TestParseWhen(unittest.TestCase):

    def test_bare_month(self):
        self.assertEqual(parse_when("March", NOW)[0], datetime(2026, 3, 1))

    def test_cue(self):
        self.assertEqual(parse_when("last week", NOW)[0], datetime(2026, 11, 23))

    def test_empty(self):
        self.assertIsNone(parse_when("", NOW))
        self.assertIsNone(parse_when(None, NOW))


if __name__ == '__main__':
    unittest.main()
