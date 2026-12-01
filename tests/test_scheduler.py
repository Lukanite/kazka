"""
Tests for self-wake timer persistence: pending timers and their reasons are
saved to a file, restored on start, and overdue ones fire late with a note.
"""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tests.support import wait_until  # noqa: E402  (isolates settings first)
from core.requests import WakeRequest  # noqa: E402
from plugins.services.scheduler import SchedulerPlugin  # noqa: E402


class SchedulerTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "state", "scheduled_wakes.json")
        self.engine = SimpleNamespace(request_queue=Queue())

    def scheduler(self, path="use-default"):
        plugin = SchedulerPlugin(self.engine, timers_file=self.path if path == "use-default" else path)
        self.addCleanup(plugin.stop)
        return plugin

    def saved(self):
        with open(self.path, encoding='utf-8') as f:
            return json.load(f)["timers"]

    def write(self, *timers):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump({"timers": list(timers)}, f)

    def wakes(self):
        found = []
        while not self.engine.request_queue.empty():
            found.append(self.engine.request_queue.get())
        return found


class TestSaving(SchedulerTestCase):

    def test_scheduling_saves_the_timer_and_its_reason(self):
        plugin = self.scheduler()
        timer = plugin.schedule_timer("in an hour", 3600, reason="Ask how the interview went")
        [saved] = self.saved()
        self.assertEqual(saved["id"], timer.id)
        self.assertEqual(saved["reason"], "Ask how the interview went")
        self.assertEqual(saved["trigger_time"], timer.trigger_time)

    def test_cancel_removes_it(self):
        plugin = self.scheduler()
        timer = plugin.schedule_timer("in an hour", 3600, reason="x")
        plugin.cancel_timer(timer.id)
        self.assertEqual(self.saved(), [])

    def test_firing_removes_it_and_queues_the_wake(self):
        plugin = self.scheduler()
        plugin.schedule_timer("soon", 0.01, reason="Check the oven")
        self.assertTrue(wait_until(lambda: not self.engine.request_queue.empty()))
        [wake] = self.wakes()
        self.assertIsInstance(wake, WakeRequest)
        self.assertEqual((wake.reason, wake.missed_due_at), ("Check the oven", ""))
        self.assertTrue(wait_until(lambda: self.saved() == []))

    def test_stop_keeps_the_file(self):
        plugin = self.scheduler()
        plugin.schedule_timer("in an hour", 3600, reason="x")
        plugin.stop()
        self.assertEqual(len(self.saved()), 1)

    def test_callback_timers_stay_in_memory(self):
        plugin = self.scheduler()
        plugin.schedule_timer("in an hour", 3600, callback=lambda *a: None, reason="internal")
        plugin.schedule_timer("in two hours", 7200, reason="saved")
        self.assertEqual([t["reason"] for t in self.saved()], ["saved"])

    def test_no_file_means_memory_only(self):
        plugin = self.scheduler(path=None)
        plugin.schedule_timer("in an hour", 3600, reason="x")
        plugin.start()
        self.assertFalse(os.path.exists(self.path))

    def test_cancelled_while_firing_does_not_wake(self):
        plugin = self.scheduler()
        timer = plugin.schedule_timer("in an hour", 3600, reason="x")
        plugin.cancel_timer(timer.id)
        plugin._timer_fired(timer.id)
        self.assertEqual(self.wakes(), [])


class TestRestoring(SchedulerTestCase):

    def test_future_timers_are_scheduled_again(self):
        due = datetime.now() + timedelta(hours=2)
        self.write({"id": "abc12345", "delay_description": "in two hours", "trigger_time": due.isoformat(),
                    "created_at": "2026-12-01T09:00:00", "reason": "Ask about the dentist"})
        plugin = self.scheduler()
        plugin.start()
        [timer] = plugin.list_timers()
        self.assertEqual((timer.id, timer.reason), ("abc12345", "Ask about the dentist"))
        remaining = timer.timer_thread.interval
        self.assertAlmostEqual(remaining, 7200, delta=5)
        self.assertEqual(self.wakes(), [])

    def test_overdue_timers_fire_late_with_their_due_time(self):
        due = datetime.now() - timedelta(hours=3)
        self.write({"id": "late0001", "delay_description": "at noon", "trigger_time": due.isoformat(),
                    "created_at": "2026-12-01T09:00:00", "reason": "Lunch reminder"})
        plugin = self.scheduler()
        with patch.object(SchedulerPlugin, 'OVERDUE_DELAY_SECONDS', 0.01):
            plugin.start()
        self.assertTrue(wait_until(lambda: not self.engine.request_queue.empty()))
        [wake] = self.wakes()
        self.assertEqual((wake.timer_id, wake.reason), ("late0001", "Lunch reminder"))
        self.assertEqual(wake.missed_due_at, due.isoformat())
        self.assertTrue(wait_until(lambda: self.saved() == []))

    def test_unreadable_entries_are_skipped(self):
        due = datetime.now() + timedelta(hours=1)
        self.write({"id": "ok000001", "trigger_time": due.isoformat(), "reason": "fine"},
                   {"id": "bad00001", "trigger_time": "not a time"},
                   {"reason": "no id or time"})
        plugin = self.scheduler()
        plugin.start()
        self.assertEqual([t.id for t in plugin.list_timers()], ["ok000001"])

    def test_corrupt_file_starts_empty(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'w') as f:
            f.write("{not json")
        plugin = self.scheduler()
        plugin.start()
        self.assertEqual(plugin.list_timers(), [])

    def test_restart_round_trip(self):
        first = self.scheduler()
        first.schedule_timer("tomorrow", 86400, reason="Ask how the move went")
        first.stop()
        second = self.scheduler()
        second.start()
        self.assertEqual([t.reason for t in second.list_timers()], ["Ask how the move went"])


class TestLateWakeNotice(unittest.TestCase):

    def test_notice_says_when_it_was_due(self):
        from core.engine import AssistantEngine
        engine = AssistantEngine()
        started = []
        engine._start_turn = lambda text, metadata, role="user": started.append(text)
        engine._wake_internal("late0001", "at noon", "Lunch reminder", missed_due_at="2026-12-01T12:00:00")
        self.assertIn("It was due Tuesday 2026-12-01 12:00", started[0])
        self.assertIn("while you were not running", started[0])
        self.assertIn("Your reason for scheduling it: Lunch reminder", started[0])

    def test_on_time_notice_is_unchanged(self):
        from core.engine import AssistantEngine
        engine = AssistantEngine()
        started = []
        engine._start_turn = lambda text, metadata, role="user": started.append(text)
        engine._wake_internal("t1", "in 10 minutes", "Oven")
        self.assertNotIn("was due", started[0])


if __name__ == '__main__':
    unittest.main()
