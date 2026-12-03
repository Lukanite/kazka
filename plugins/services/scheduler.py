"""
Scheduler Service Plugin.

Manages timers for self-wake functionality. Pending timers and their
reasons are saved to [scheduler] timers_file, so a promise to follow up
survives a restart: on start they're scheduled again, and any that came
due while Kazka wasn't running fire straight away, marked as late.
"""

import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Callable, List

from core.plugin_base import ServicePlugin


@dataclass
class ScheduledTimer:
    """Represents a scheduled timer."""
    id: str
    delay_description: str  # Human-readable description of the delay
    trigger_time: str  # ISO 8601 timestamp
    created_at: str  # ISO 8601 timestamp
    reason: str = ""  # The assistant's note to itself about why it set this timer
    is_active: bool = True
    timer_thread: Optional[threading.Timer] = None


class SchedulerPluginApi:
    """Narrow facade over SchedulerPlugin for external consumers (tools).

    Exposes only the scheduling surface — not lifecycle methods like
    start/stop or the engine reference. Construct via plugin.api().
    """

    def __init__(self, plugin: 'SchedulerPlugin'):
        self._plugin = plugin

    def schedule_timer(self, delay_description: str, delay_seconds: float,
                       callback: Optional[Callable] = None, reason: str = "") -> ScheduledTimer:
        return self._plugin.schedule_timer(delay_description, delay_seconds, callback, reason)

    def cancel_timer(self, timer_id: str) -> bool:
        return self._plugin.cancel_timer(timer_id)

    def list_timers(self, active_only: bool = True) -> List[ScheduledTimer]:
        return self._plugin.list_timers(active_only)


class SchedulerPlugin(ServicePlugin):
    """
    Service plugin that manages timers for self-wake events.

    Timers fire on background threads but route their effects through
    the engine's request queue to stay thread-safe. Pending timers are
    written to timers_file whenever they change (None keeps them in memory
    only). A timer with a direct callback can't be saved; it's kept in
    memory like before.
    """

    # Delay before restored overdue timers fire, so the engine is up first
    OVERDUE_DELAY_SECONDS = 2.0

    def __init__(self, engine: 'AssistantEngine', max_timers: Optional[int] = None,
                 timers_file: Optional[str] = "default"):
        super().__init__(engine, "scheduler")
        from core.config import config
        self.max_timers = max_timers if max_timers is not None else config.scheduler.max_timers
        self.timers_file = config.scheduler.timers_file if timers_file == "default" else timers_file

        self.timers: Dict[str, ScheduledTimer] = {}
        self._lock = threading.Lock()
        # Timers that have a direct callback; they live in memory only
        self._unsaved: set = set()
        # Restored timers that were overdue: timer id -> when they were due
        self._missed: Dict[str, str] = {}

    def api(self) -> 'SchedulerPluginApi':
        """Return a narrow facade for external consumers (tools)."""
        return SchedulerPluginApi(self)

    def start(self):
        """Restore saved timers, then report the scheduler active."""
        restored = self._restore()
        note = f", {restored} restored" if restored else ""
        print(f"   ⏰ Scheduler active (max {self.max_timers} timers{note})")

    def stop(self):
        """
        Stop all timer threads. Saved timers stay in the timers file and are
        restored on the next start.
        """
        with self._lock:
            for timer in self.timers.values():
                if timer.is_active and timer.timer_thread:
                    timer.timer_thread.cancel()
                    timer.is_active = False
            self.timers.clear()
            self._unsaved.clear()
        saved = " (pending ones are saved)" if self.timers_file else ""
        print(f"   ⏰ Scheduler shutdown: all timers stopped{saved}")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save_locked(self):
        """Write the pending timers to timers_file. Call with self._lock held."""
        if not self.timers_file:
            return
        pending = [
            {"id": t.id, "delay_description": t.delay_description, "trigger_time": t.trigger_time,
             "created_at": t.created_at, "reason": t.reason}
            for t in self.timers.values() if t.is_active and t.id not in self._unsaved
        ]
        try:
            directory = os.path.dirname(self.timers_file)
            if directory:
                os.makedirs(directory, exist_ok=True)
            temp_path = f"{self.timers_file}.tmp"
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump({"timers": pending}, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, self.timers_file)
        except Exception as e:
            print(f"   ⚠️  Failed to save timers: {e}")

    def _restore(self) -> int:
        """Schedule the timers saved in timers_file again. Returns how many."""
        if not self.timers_file or not os.path.exists(self.timers_file):
            return 0
        try:
            with open(self.timers_file, 'r', encoding='utf-8') as f:
                saved = json.load(f).get("timers", [])
        except Exception as e:
            print(f"   ⚠️  Failed to read saved timers from {self.timers_file}: {e}")
            return 0

        now = datetime.now()
        restored = 0
        with self._lock:
            for item in saved:
                try:
                    timer_id = str(item["id"])
                    trigger = datetime.fromisoformat(item["trigger_time"])
                except (KeyError, TypeError, ValueError):
                    print(f"   ⚠️  Skipping unreadable saved timer: {item}")
                    continue
                if timer_id in self.timers:
                    continue
                delay = (trigger - now).total_seconds()
                if delay <= 0:
                    self._missed[timer_id] = trigger.isoformat()
                    delay = self.OVERDUE_DELAY_SECONDS
                timer = ScheduledTimer(
                    id=timer_id,
                    delay_description=str(item.get("delay_description", "")),
                    trigger_time=trigger.isoformat(),
                    created_at=str(item.get("created_at", "")),
                    reason=str(item.get("reason", "")),
                    is_active=True,
                )
                timer.timer_thread = threading.Timer(delay, self._timer_fired, args=(timer_id, None))
                timer.timer_thread.daemon = True
                self.timers[timer_id] = timer
                timer.timer_thread.start()
                restored += 1
        return restored

    def schedule_timer(self, delay_description: str, delay_seconds: float,
                       callback: Optional[Callable] = None, reason: str = "") -> ScheduledTimer:
        """
        Schedule a new timer.

        Args:
            delay_description: Human-readable description (e.g., "30 minutes")
            delay_seconds: Delay in seconds
            callback: Optional callback when timer fires (timer_id, delay_description)
            reason: Why the timer was set; delivered back to the LLM when it fires

        Returns:
            ScheduledTimer object

        Raises:
            ValueError: If max timers limit reached
        """
        with self._lock:
            active_count = sum(1 for t in self.timers.values() if t.is_active)
            if active_count >= self.max_timers:
                raise ValueError(f"Maximum number of timers ({self.max_timers}) reached")

            timer_id = str(uuid.uuid4())[:8]
            now = datetime.now()
            trigger_time = datetime.fromtimestamp(now.timestamp() + delay_seconds)

            timer = ScheduledTimer(
                id=timer_id,
                delay_description=delay_description,
                trigger_time=trigger_time.isoformat(),
                created_at=now.isoformat(),
                reason=reason,
                is_active=True
            )

            timer.timer_thread = threading.Timer(
                delay_seconds,
                self._timer_fired,
                args=(timer_id, callback)
            )
            timer.timer_thread.daemon = True
            timer.timer_thread.start()

            self.timers[timer_id] = timer
            if callback is not None:
                self._unsaved.add(timer_id)
            self._save_locked()
            return timer

    def cancel_timer(self, timer_id: str) -> bool:
        """
        Cancel a timer by ID.

        Returns:
            True if cancelled, False if not found
        """
        with self._lock:
            timer = self.timers.get(timer_id)
            if not timer:
                return False

            if timer.timer_thread:
                timer.timer_thread.cancel()
            timer.is_active = False
            self._save_locked()
            return True

    def list_timers(self, active_only: bool = True) -> List[ScheduledTimer]:
        """List all timers, optionally filtering to active only."""
        with self._lock:
            timers = list(self.timers.values())
            if active_only:
                timers = [t for t in timers if t.is_active]
            return timers

    def _timer_fired(self, timer_id: str, callback: Optional[Callable] = None):
        """
        Internal callback when a timer fires (runs on timer's background thread).

        Routes the wake event through the engine's request queue so that
        conversation mutations happen on the engine thread.
        """
        with self._lock:
            timer = self.timers.get(timer_id)
            if not timer:
                return
            if not timer.is_active:
                return  # Cancelled while its thread was already firing
            timer.is_active = False
            delay_description = timer.delay_description
            reason = timer.reason
            missed_due_at = self._missed.pop(timer_id, "")
            self._save_locked()

        # Route through the engine's request queue
        from core.requests import WakeRequest
        self.engine.request_queue.put(WakeRequest(
            timer_id=timer_id,
            delay_description=delay_description,
            reason=reason,
            missed_due_at=missed_due_at
        ))

        # Execute optional direct callback (for custom use)
        if callback:
            try:
                callback(timer_id, delay_description)
            except Exception as e:
                print(f"   ⏰ Timer callback error: {e}")
