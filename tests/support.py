"""
Shared test helpers: a scripted fake LLM, condition waits instead of fixed
sleeps, and a base class that runs a real engine and always shuts it down.

Import this before anything from core/ (it isolates the settings first; see
tests/__init__.py).
"""

import os
import sys
import threading
import time
import unittest
from typing import Callable, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tests  # noqa: F401,E402  (isolates settings before core is imported)
from core.engine import AssistantEngine  # noqa: E402
from core.llm_interface import Complete, ContentChunk  # noqa: E402

# A FakeLLM script item that pauses the stream until the test sets llm.release
BLOCK = object()

DEFAULT_TIMEOUT = 5.0


def wait_until(predicate: Callable[[], bool], timeout: float = DEFAULT_TIMEOUT,
               interval: float = 0.01) -> bool:
    """Poll until predicate() is true. Returns its final value, so use it in an assert."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class FakeLLM:
    """
    Replays one script step per query() call. A step is a list of response
    events; the BLOCK sentinel makes the stream wait until `release` is set.

    Once the script runs out, each query replies with `reply` (or nothing).
    """

    def __init__(self, steps=(), reply: Optional[str] = None):
        self.steps = list(steps)
        self.reply = reply
        self.calls = 0
        self.release = threading.Event()
        self.closed = threading.Event()
        self.system_prompt = ""

    def query(self, user_message=None, conversation_history=None, tools=None, streaming=False):
        self.calls += 1
        if self.steps:
            step = self.steps.pop(0)
        elif self.reply is not None:
            step = [ContentChunk(self.reply), Complete()]
        else:
            step = [Complete()]
        try:
            for item in step:
                if item is BLOCK:
                    self.release.wait(timeout=10)
                    continue
                yield item
        finally:
            self.closed.set()


def use_llm(engine: AssistantEngine, *steps, reply: Optional[str] = None) -> FakeLLM:
    """Swap the engine's conversation LLM for a FakeLLM."""
    llm = FakeLLM(steps, reply=reply)
    engine.conversation_manager.llm_interface = llm
    return llm


def settle(engine: AssistantEngine, timeout: float = DEFAULT_TIMEOUT):
    """
    Wait until the engine has handled every request queued before this call.

    The engine handles its queue in order on one thread, so a barrier message
    sent now is handled after them. Use it before asserting that something
    did *not* happen, instead of sleeping and hoping.
    """
    if not engine.has_endpoint("_test", "barrier"):
        engine.register_endpoint("_test", "barrier", lambda data: data['done'].set())
    done = threading.Event()
    engine.endpoint_send("_test", "barrier", {'done': done})
    if not done.wait(timeout):
        raise AssertionError(f"engine did not drain its queue within {timeout}s")


def stop_engine(engine: AssistantEngine, thread: threading.Thread, timeout: float = DEFAULT_TIMEOUT):
    """Shut an engine down without saving memories and wait for its thread."""
    llm = engine.conversation_manager.llm_interface
    if isinstance(llm, FakeLLM):
        llm.release.set()
    if thread.is_alive():
        engine.shutdown(save_memories=False)
        thread.join(timeout)
    if thread.is_alive():
        raise AssertionError(f"engine thread still running {timeout}s after shutdown")


class EngineTestCase(unittest.TestCase):
    """
    Base class for tests that run a real engine.

    start_engine() runs it on a daemon thread and registers a cleanup that
    shuts it down, so a failing setUp or test can't leave it running.
    """

    def start_engine(self, engine: Optional[AssistantEngine] = None) -> AssistantEngine:
        engine = engine or AssistantEngine()
        thread = threading.Thread(target=engine.run, daemon=True, name="TestEngine")
        engine.engine_thread = thread
        self.addCleanup(stop_engine, engine, thread)
        thread.start()
        if not wait_until(lambda: engine.running):
            self.fail("engine thread did not start")
        return engine
