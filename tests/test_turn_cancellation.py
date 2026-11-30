"""
Tests for turn execution off the engine thread and turn cancellation.

Uses a scripted fake LLM so no server is needed. Each LLM call follows a
script step: a list of events, where the sentinel BLOCK makes the stream
wait (like an LLM between tokens) until the test releases it.
"""

import os
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.config import config
from core.engine import AssistantEngine
from core.llm_interface import (
    ContentChunk, Complete, HistoryMessage, ToolCallsRequested,
)
from core.plugin_base import OutputPlugin, QueuedOutputPlugin, ServicePlugin
from core.tool_manager import ToolCallResult
from core.turn import (
    TurnState, TOOL_NOT_RUN_RESULT, TOOL_ABANDONED_RESULT,
    TurnEdit, TurnRecord, EDIT_DEFERRED, choose_cut,
)
from core.llm_interface import ConversationManager, INTERRUPTED_MARKER
import core.engine as engine_module

BLOCK = object()


def wait_until(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class FakeLLM:
    """Replays one script step per query() call."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = 0
        self.release = threading.Event()
        self.closed = threading.Event()
        self.system_prompt = ""

    def query(self, user_message=None, conversation_history=None, tools=None, streaming=False):
        self.calls += 1
        step = self.steps.pop(0) if self.steps else [Complete()]
        try:
            for item in step:
                if item is BLOCK:
                    self.release.wait(timeout=10)
                    continue
                yield item
        finally:
            self.closed.set()


class FakeToolManager:
    def __init__(self, block: threading.Event = None):
        self.block = block
        self.started = threading.Event()
        self.executed = []

    def get_openai_tools(self):
        return []

    def get_tool_pre_tool_speak(self, name):
        return True

    def execute_tool(self, name, args):
        self.started.set()
        if self.block is not None:
            self.block.wait(timeout=10)
        self.executed.append(name)
        return ToolCallResult(success=True, response=f"{name} done", tool_name=name)


class RecordingOutput(OutputPlugin):
    def __init__(self, engine, name="recorder"):
        super().__init__(engine, name)
        self.chunks = []
        self.cancels = []
        self.cancel_result = None  # What on_cancel returns (None, a TurnEdit or EDIT_DEFERRED)
        self.edits = []

    def start(self):
        pass

    def stop(self):
        pass

    def output(self, text, metadata):
        self.chunks.append((text, dict(metadata)))

    def on_turn_edited(self, turn_id, message_id, heard_text):
        self.edits.append((message_id, heard_text))

    def output_chunk(self, text, metadata, is_final=False):
        self.chunks.append((text, dict(metadata)))

    def on_cancel(self, turn_id, metadata):
        super().on_cancel(turn_id, metadata)
        self.cancels.append(turn_id)
        result = self.cancel_result
        return result(turn_id) if callable(result) else result


class RecordingService(ServicePlugin):
    def __init__(self, engine):
        super().__init__(engine, "recorder_service")
        self.events = []

    def start(self):
        pass

    def stop(self):
        pass

    def on_interaction_start(self, text, metadata, images=None):
        self.events.append(("start", text))

    def on_interaction_end(self):
        self.events.append(("end",))


def tool_call(call_id, name="lights"):
    return {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': '{}'}}


class EngineTurnTestCase(unittest.TestCase):

    def setUp(self):
        self._saved_streaming = config.network.enable_streaming
        config.network.enable_streaming = True

        self.engine = AssistantEngine()
        self.output = RecordingOutput(self.engine)
        self.service = RecordingService(self.engine)
        self.engine.register_output("recorder", self.output)
        self.engine.register_service("recorder_service", self.service)
        self.engine.tool_manager = FakeToolManager()

        self.engine_thread = threading.Thread(target=self.engine.run, daemon=True)
        self.engine.engine_thread = self.engine_thread
        self.engine_thread.start()
        self.assertTrue(wait_until(lambda: self.engine.running))

    def tearDown(self):
        llm = self.engine.conversation_manager.llm_interface
        if isinstance(llm, FakeLLM):
            llm.release.set()
        if self.engine.running:
            self.engine.shutdown(save_memories=False)
        self.engine_thread.join(timeout=5)
        config.network.enable_streaming = self._saved_streaming

    def use_llm(self, *steps) -> FakeLLM:
        llm = FakeLLM(steps)
        self.engine.conversation_manager.llm_interface = llm
        return llm

    @property
    def history(self):
        return self.engine.conversation_manager.conversation_history

    def turn_done(self):
        return self.engine._turn is None and ("end",) in self.service.events

    # ------------------------------------------------------------------

    def test_streaming_turn_commits_history_with_message_ids(self):
        self.use_llm([ContentChunk("Hello "), ContentChunk("there"), Complete()])

        self.engine.process_input("hi", {'source': 'TEXT'})
        self.assertTrue(wait_until(self.turn_done))

        self.assertEqual([m.role for m in self.history], ["user", "assistant"])
        self.assertEqual(self.history[0].content, "hi")
        reply = self.history[1]
        self.assertEqual(reply.content, "Hello there")
        self.assertFalse(reply.interrupted)

        content_chunks = [(t, m) for t, m in self.output.chunks if t]
        self.assertEqual([t for t, _ in content_chunks], ["Hello ", "there"])
        for _, meta in content_chunks:
            self.assertEqual(meta['message_id'], reply.message_id)
            self.assertIn('turn_id', meta)
        self.assertEqual(self.service.events, [("start", "hi"), ("end",)])

    def test_non_streaming_turn_with_tool(self):
        config.network.enable_streaming = False
        self.use_llm(
            [ToolCallsRequested(tool_calls=[tool_call("t1")], pre_tool_content="On it.")],
            [ContentChunk("All off.", is_final=True), Complete()],
        )

        self.engine.process_input("lights off", {'source': 'TEXT'})
        self.assertTrue(wait_until(self.turn_done))

        self.assertEqual([m.role for m in self.history], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(self.history[3].content, "All off.")
        texts = [t for t, _ in self.output.chunks]
        self.assertEqual(texts, ["On it.", "All off."])
        self.assertEqual(self.output.chunks[1][1]['message_id'], self.history[3].message_id)

    def test_engine_stays_responsive_during_turn(self):
        self.use_llm([ContentChunk("thinking..."), BLOCK, Complete()])
        self.engine.register_endpoint("probe", "ping", lambda data: "pong")

        self.engine.process_input("hi", {'source': 'TEXT'})
        self.assertTrue(wait_until(lambda: self.engine._turn is not None))

        started = time.time()
        self.assertEqual(self.engine.endpoint_call("probe", "ping", {}, timeout=2.0), "pong")
        self.assertLess(time.time() - started, 1.0)
        self.assertIsNotNone(self.engine._turn)  # Turn still running

    def test_cancel_mid_stream_keeps_partial_text(self):
        llm = self.use_llm([ContentChunk("Sure, I'll turn"), BLOCK, ContentChunk(" it off"), Complete()])

        self.engine.process_input("lights off", {'source': 'TEXT'})
        self.assertTrue(wait_until(lambda: any(t for t, _ in self.output.chunks)))

        self.engine.cancel_turn("test")
        self.assertTrue(wait_until(self.turn_done))

        self.assertEqual([m.role for m in self.history], ["user", "assistant"])
        self.assertEqual(self.history[1].content, "Sure, I'll turn")
        self.assertTrue(self.history[1].interrupted)
        self.assertEqual(len(self.output.cancels), 1)

        # The abandoned worker wakes up later; nothing it produces gets out.
        chunks_before = list(self.output.chunks)
        llm.release.set()
        self.assertTrue(llm.closed.wait(timeout=3))
        time.sleep(0.1)
        self.assertEqual(self.output.chunks, chunks_before)
        self.assertEqual(len(self.history), 2)

    def test_cancel_waits_for_running_tool(self):
        tool_block = threading.Event()
        tools = FakeToolManager(block=tool_block)
        self.engine.tool_manager = tools
        llm = self.use_llm(
            [ToolCallsRequested(tool_calls=[tool_call("t1")], pre_tool_content="On it.")],
            [ContentChunk("Done!"), Complete()],
        )

        self.engine.process_input("lights off", {'source': 'TEXT'})
        self.assertTrue(tools.started.wait(timeout=3))

        self.engine.cancel_turn("test")
        time.sleep(0.2)
        self.assertIsNotNone(self.engine._turn, "turn must wait for the running tool")
        self.assertEqual(len(self.output.cancels), 1)

        tool_block.set()
        self.assertTrue(wait_until(self.turn_done))

        self.assertEqual([m.role for m in self.history], ["user", "assistant", "tool"])
        self.assertEqual(self.history[1].tool_calls[0]['id'], "t1")
        self.assertEqual(self.history[2].content, "lights done")  # Real result, not a placeholder
        self.assertEqual(llm.calls, 1, "no continuation after cancel")

    def test_input_during_turn_waits_for_it(self):
        llm = self.use_llm(
            [ContentChunk("first"), BLOCK, Complete()],
            [ContentChunk("second"), Complete()],
        )

        self.engine.process_input("one", {'source': 'TEXT'})
        self.assertTrue(wait_until(lambda: self.engine._turn is not None))
        self.engine.process_input("two", {'source': 'TEXT'})
        time.sleep(0.2)
        self.assertEqual(llm.calls, 1, "second input must wait for the first turn")

        llm.release.set()
        self.assertTrue(wait_until(lambda: len(self.history) == 4))
        self.assertEqual([m.content for m in self.history], ["one", "first", "two", "second"])

    def test_reset_cancels_turn_and_runs_before_queued_input(self):
        self.engine._rebuild_fresh_context = lambda: self.engine.conversation_manager.clear_history()
        llm = self.use_llm(
            [ContentChunk("first"), BLOCK, Complete()],
            [ContentChunk("second"), Complete()],
        )

        self.engine.process_input("one", {'source': 'TEXT'})
        self.assertTrue(wait_until(lambda: self.engine._turn is not None))
        self.engine.process_input("two", {'source': 'TEXT'})
        self.engine.reset_conversation()

        self.assertTrue(wait_until(lambda: [m.content for m in self.history] == ["two", "second"]))
        self.assertEqual(len(self.output.cancels), 1)

    def test_cancel_without_active_turn_still_stops_outputs(self):
        self.use_llm([ContentChunk("done"), Complete()])
        self.engine.process_input("hi", {'source': 'TEXT'})
        self.assertTrue(wait_until(self.turn_done))
        turn_id = self.output.chunks[0][1]['turn_id']

        self.engine.cancel_turn("test")
        self.assertTrue(wait_until(lambda: self.output.cancels == [turn_id]))
        self.assertEqual(len(self.history), 2)  # History untouched

    def test_reset_and_undo_stop_finished_turn_before_discard(self):
        for action in (self.engine.reset_conversation, self.engine.undo_turn):
            with self.subTest(action=action.__name__):
                self.use_llm([ContentChunk("still speaking"), Complete()])
                self.service.events.clear()
                self.engine.process_input("talk", {'source': 'PTT'})
                self.assertTrue(wait_until(self.turn_done))
                turn_id = self.engine._last_turn.turn_id
                # Keep reset local: skip memory loading and cache warmup.
                with patch.object(self.engine, '_warmup_llm_cache'), patch.object(
                        self.engine, '_initialize_memory'), patch.object(
                        self.engine.memory_manager, 'get_resume_history', return_value=''):
                    action()
                    self.assertTrue(wait_until(lambda: self.engine._last_turn is None))
                self.assertIn(turn_id, self.output.cancels)
                self.assertFalse(self.history)

    def test_shutdown_during_blocked_turn_exits_promptly(self):
        self.use_llm([ContentChunk("..."), BLOCK, Complete()])
        self.engine.process_input("hi", {'source': 'TEXT'})
        self.assertTrue(wait_until(lambda: self.engine._turn is not None))

        self.engine.shutdown(save_memories=False)
        self.engine_thread.join(timeout=3)
        self.assertFalse(self.engine_thread.is_alive())
        self.assertEqual([m.role for m in self.history], ["user", "assistant"])


class TestTurnState(unittest.TestCase):

    def test_unanswered_tool_calls_get_placeholder_results(self):
        state = TurnState("t", [], HistoryMessage(role="user", content="go"))
        state.complete_tool_calls("m1", "", [tool_call("a"), tool_call("b")])
        self.assertTrue(state.begin_tool("a"))
        self.assertTrue(state.end_tool(HistoryMessage(role="tool", content="ok", tool_call_id="a")))

        self.assertTrue(state.request_cancel())
        self.assertFalse(state.begin_tool("b"))

        messages = state.seal()
        self.assertEqual([(m.role, m.tool_call_id) for m in messages],
                         [("user", None), ("assistant", None), ("tool", "a"), ("tool", "b")])
        self.assertEqual(messages[3].content, TOOL_NOT_RUN_RESULT)

    def test_abandoned_tool_is_marked_uncertain(self):
        state = TurnState("t", [])
        state.complete_tool_calls("m1", "", [tool_call("a")])
        self.assertTrue(state.begin_tool("a"))
        self.assertFalse(state.request_cancel())  # Tool still running

        messages = state.seal()  # Grace period ran out
        self.assertEqual(messages[-1].content, TOOL_ABANDONED_RESULT)
        # The tool's late result is ignored
        self.assertFalse(state.end_tool(HistoryMessage(role="tool", content="ok", tool_call_id="a")))
        self.assertEqual(state.seal(), [])

    def test_context_includes_base_and_staged(self):
        base = [HistoryMessage(role="user", content="old")]
        state = TurnState("t", base, HistoryMessage(role="user", content="new"))
        base.append(HistoryMessage(role="assistant", content="not in snapshot"))
        self.assertEqual([m.content for m in state.context()], ["old", "new"])


class TestQueuedOutputCancel(unittest.TestCase):

    def test_cancel_drops_queued_items_for_that_turn_only(self):
        processed = []
        gate = threading.Event()

        class SlowOutput(QueuedOutputPlugin):
            interrupted = 0

            def start_internal(self):
                pass

            def _process_output(self, text, metadata):
                gate.wait(timeout=5)
                processed.append(text)

            def interrupt_current(self):
                SlowOutput.interrupted += 1

        plugin = SlowOutput(engine=None, name="slow")
        plugin.start()
        try:
            plugin.output("busy", {'turn_id': 'a'})
            time.sleep(0.1)  # Worker is now blocked on "busy"
            plugin.output("a2", {'turn_id': 'a'})
            plugin.output("b1", {'turn_id': 'b'})
            plugin.output("a3", {'turn_id': 'a'})

            plugin.on_cancel('a', {'turn_id': 'a'})
            self.assertEqual(SlowOutput.interrupted, 1)

            gate.set()
            self.assertTrue(wait_until(lambda: processed == ["busy", "b1"]))
        finally:
            gate.set()
            plugin.stop()


class EngineEditTests(EngineTurnTestCase):
    """Edits: rewriting a cancelled turn to what the user perceived."""

    def last_reply_id(self):
        return next(m.message_id for m in reversed(self.history) if m.role == "assistant")

    def test_deferred_edit_rewrites_turn_before_next_input(self):
        llm = self.use_llm(
            [ContentChunk("Sure. I will turn them off now."), Complete()],
            [ContentChunk("ok"), Complete()],
        )
        self.engine.process_input("lights off", {'source': 'TEXT'})
        self.assertTrue(wait_until(self.turn_done))
        reply_id = self.last_reply_id()

        # Like TTS still speaking a finished reply: report comes later
        self.output.cancel_result = EDIT_DEFERRED
        self.engine.cancel_turn("test")
        self.assertTrue(wait_until(lambda: self.output.cancels))

        self.engine.process_input("wait", {'source': 'TEXT'})
        time.sleep(0.2)
        self.assertEqual(llm.calls, 1, "next input waits for the edit report")

        self.engine.report_turn_edit(self.output.cancels[0], "recorder", TurnEdit(reply_id, "Sure. "))
        self.assertTrue(wait_until(lambda: len(self.history) == 4))

        reply = self.history[1]
        self.assertEqual(reply.content, "Sure. ")
        self.assertTrue(reply.interrupted)
        self.assertEqual(reply.api_content(), f"Sure. {INTERRUPTED_MARKER}")
        self.assertEqual(self.history[2].content, "wait")
        self.assertEqual(self.output.edits, [(reply_id, "Sure. ")])  # Outputs told about the rewrite

    def test_missing_report_times_out(self):
        saved = engine_module.EDIT_REPORT_TIMEOUT_SECONDS
        engine_module.EDIT_REPORT_TIMEOUT_SECONDS = 0.3
        try:
            llm = self.use_llm([ContentChunk("Hello there."), Complete()], [ContentChunk("ok"), Complete()])
            self.engine.process_input("hi", {'source': 'TEXT'})
            self.assertTrue(wait_until(self.turn_done))

            self.output.cancel_result = EDIT_DEFERRED
            self.engine.cancel_turn("test")
            self.engine.process_input("again", {'source': 'TEXT'})
            self.assertTrue(wait_until(lambda: llm.calls == 2, timeout=3))
            self.assertEqual(self.history[1].content, "Hello there.")  # No report, no change
        finally:
            engine_module.EDIT_REPORT_TIMEOUT_SECONDS = saved

    def test_earliest_cut_wins(self):
        self.use_llm([ContentChunk("One. Two. Three."), Complete()], [ContentChunk("ok"), Complete()])
        other = RecordingOutput(self.engine, name="other")
        self.engine.register_output("other", other)

        self.engine.process_input("count", {'source': 'TEXT'})
        self.assertTrue(wait_until(self.turn_done))
        reply_id = self.last_reply_id()

        self.output.cancel_result = TurnEdit(reply_id, "One. Two. ")
        other.cancel_result = TurnEdit(reply_id, "One. ")
        self.engine.cancel_turn("test")
        self.engine.process_input("next", {'source': 'TEXT'})
        self.assertTrue(wait_until(lambda: len(self.history) == 4))
        self.assertEqual(self.history[1].content, "One. ")

    def test_user_marked_edit_wins_without_cancel(self):
        self.use_llm([ContentChunk("One. Two. Three."), Complete()], [ContentChunk("ok"), Complete()])
        self.engine.process_input("count", {'source': 'WEB'})
        self.assertTrue(wait_until(self.turn_done))
        reply_id = self.last_reply_id()

        self.engine.process_input("stop there", {
            'source': 'WEB', 'edit': {'message_id': reply_id, 'heard_text': "One. Two."}})
        self.assertTrue(wait_until(lambda: len(self.history) == 4))
        self.assertEqual(self.history[1].content, "One. Two.")
        self.assertTrue(self.history[1].interrupted)
        # The edit is consumed, not passed on as input metadata
        self.assertNotIn('edit', self.output.chunks[-1][1])

    def test_invalid_edit_is_ignored(self):
        self.use_llm([ContentChunk("Hello there."), Complete()], [ContentChunk("ok"), Complete()])
        self.engine.process_input("hi", {'source': 'WEB'})
        self.assertTrue(wait_until(self.turn_done))
        reply_id = self.last_reply_id()

        self.engine.process_input("hm", {
            'source': 'WEB', 'edit': {'message_id': reply_id, 'heard_text': "Goodbye"}})
        self.assertTrue(wait_until(lambda: len(self.history) == 4))
        self.assertEqual(self.history[1].content, "Hello there.")
        self.assertFalse(self.history[1].interrupted)

    def test_cut_keeps_tool_calls_and_drops_later_text(self):
        self.use_llm(
            [ToolCallsRequested(tool_calls=[tool_call("t1")], pre_tool_content="Turning them off.")],
            [ContentChunk("All done, they're off."), Complete()],
            [ContentChunk("ok"), Complete()],
        )
        self.engine.process_input("lights off", {'source': 'TEXT'})
        self.assertTrue(wait_until(self.turn_done))
        first_id = self.history[1].message_id

        self.output.cancel_result = TurnEdit(first_id, "")  # Heard nothing at all
        self.engine.cancel_turn("test")
        self.engine.process_input("what happened?", {'source': 'TEXT'})
        self.assertTrue(wait_until(lambda: self.history[-1].content == "ok"))

        self.assertEqual([m.role for m in self.history],
                         ["user", "assistant", "tool", "user", "assistant"])
        self.assertEqual(self.history[1].tool_calls[0]['id'], "t1")
        self.assertEqual(self.history[1].api_content(), INTERRUPTED_MARKER)
        self.assertEqual(self.history[2].content, "lights done")

    def test_cancel_trims_to_what_was_broadcast(self):
        # The worker staged text that never reached outputs: it was still
        # queued when the turn was cancelled.
        self.use_llm([ContentChunk("ok"), Complete()])
        record = TurnRecord(turn_id="t", metadata={}, broadcast={"m1": "Heard this"},
                            message_ids=["u", "m1"], assistant_ids=["m1"], cancelled=True)
        cut = choose_cut(record, [])
        self.assertEqual((cut.message_id, cut.heard_text), ("m1", "Heard this"))

        record.broadcast = {}
        cut = choose_cut(record, [])
        self.assertEqual((cut.message_id, cut.heard_text), ("m1", ""))

    def test_sleep_settles_pending_edits_first(self):
        self.use_llm([ContentChunk("Long story. Very long."), Complete()])
        self.engine.process_input("story", {'source': 'TEXT'})
        self.assertTrue(wait_until(self.turn_done))
        reply_id = self.last_reply_id()

        seen = []
        self.engine.memory_manager.save_conversation_log = lambda history: seen.append(
            [m.content for m in history]) or None
        self.engine.memory_manager.process_and_save = lambda history, log_path=None: None
        self.engine._rebuild_fresh_context = lambda: self.engine.conversation_manager.clear_history()

        self.output.cancel_result = TurnEdit(reply_id, "Long story. ")
        self.engine.cancel_turn("test")
        self.engine.sleep()
        self.assertTrue(wait_until(lambda: seen))
        self.assertEqual(seen[0], ["story", "Long story. "])


class TestApplyCut(unittest.TestCase):

    def make(self, *messages):
        manager = ConversationManager(llm_interface=None)
        manager.conversation_history = list(messages)
        return manager

    def test_cut_mid_message_drops_later_text_only(self):
        user = HistoryMessage(role="user", content="go")
        a1 = HistoryMessage(role="assistant", content="Okay, doing it.", tool_calls=[tool_call("t")])
        tool = HistoryMessage(role="tool", content="done", tool_call_id="t")
        a2 = HistoryMessage(role="assistant", content="Finished!")
        manager = self.make(user, a1, tool, a2)
        ids = [m.message_id for m in manager.conversation_history]

        self.assertTrue(manager.apply_cut(ids, a1.message_id, "Okay, "))
        self.assertEqual([m.role for m in manager.conversation_history], ["user", "assistant", "tool"])
        self.assertEqual(a1.content, "Okay, ")
        self.assertTrue(a1.interrupted)

    def test_full_prefix_is_a_no_op(self):
        a1 = HistoryMessage(role="assistant", content="All of it.")
        manager = self.make(a1)
        self.assertFalse(manager.apply_cut([a1.message_id], a1.message_id, "All of it."))
        self.assertFalse(a1.interrupted)

    def test_messages_outside_the_turn_are_untouched(self):
        old = HistoryMessage(role="assistant", content="Earlier reply.")
        a1 = HistoryMessage(role="assistant", content="Now this.")
        manager = self.make(old, a1)
        self.assertFalse(manager.apply_cut([a1.message_id], old.message_id, ""))
        self.assertEqual(old.content, "Earlier reply.")


class TestTTSHeardPrefix(unittest.TestCase):

    def setUp(self):
        from plugins.outputs.tts_plugin import TTSOutputPlugin
        self.plugin = TTSOutputPlugin(engine=None)

        class Manager:
            last_completed = False
            last_fraction = 0.0
        self.plugin.tts_manager = Manager()

    def heard(self, text, fraction=None, elapsed=0.0):
        self.plugin.tts_manager.last_fraction = fraction
        return self.plugin._heard_prefix(text, elapsed)

    def test_snaps_back_to_last_full_sentence(self):
        text = "First one. Second one. Third one."
        self.assertEqual(self.heard(text, fraction=0.0), "")
        self.assertEqual(self.heard(text, fraction=0.5), "First one. ")
        self.assertEqual(self.heard(text, fraction=0.99), "First one. Second one. ")

    def test_stage_directions_do_not_count_as_spoken(self):
        text = "[a very long stage direction that is never spoken aloud] Hi. Bye."
        # "Hi." and "Bye." are about half the spoken length each
        self.assertEqual(self.heard(text, fraction=0.6), "[a very long stage direction that is never spoken aloud] Hi. ")

    def test_uses_speaking_rate_when_fraction_unknown(self):
        text = "Short. " + "x" * 200 + "."
        self.assertEqual(self.heard(text, fraction=None, elapsed=1.0), "Short. ")

    def test_completed_means_everything(self):
        self.plugin.tts_manager.last_completed = True
        self.assertEqual(self.heard("All. Of. It.", fraction=1.0), "All. Of. It.")

    def test_on_cancel_reports_queued_item_as_unheard(self):
        self.plugin.output("Later.", {'turn_id': 'T', 'message_id': 'm2'})
        result = self.plugin.on_cancel('T', {'turn_id': 'T'})
        self.assertEqual(result, TurnEdit('m2', ""))
        self.assertTrue(self.plugin.output_queue.empty())

    def test_on_cancel_defers_while_playing(self):
        self.plugin.engine = Mock()
        item = self.dequeue()
        def play(text, *, cancelled, begin_playback):
            self.assertTrue(begin_playback())
            self.assertIs(self.plugin.on_cancel('T', {}), EDIT_DEFERRED)
            self.assertTrue(cancelled())
        self.plugin._speak = play
        self.plugin._process_output(**item)
        self.plugin.engine.report_turn_edit.assert_called_once_with('T', 'tts', TurnEdit('m1', ''))

    def dequeue(self):
        self.plugin.output("Hi.", {'turn_id': 'T', 'message_id': 'm1'})
        return self.plugin.output_queue.get_nowait()

    def test_cancel_after_dequeue_before_speak(self):
        item = self.dequeue()
        self.assertEqual(self.plugin.on_cancel('T', {}), TurnEdit('m1', ''))
        self.plugin._speak = Mock()
        self.plugin._process_output(**item)
        self.plugin._speak.assert_not_called()

    def test_cancel_before_manager_samples_generation(self):
        from plugins.outputs.tts import TTSManager
        manager = TTSManager.__new__(TTSManager)
        manager._generation = 0
        manager.remote_tts = Mock()
        manager.local_tts = None
        item = self.dequeue()
        def speak(text, **playback):
            self.assertEqual(self.plugin.on_cancel('T', {}), TurnEdit('m1', ''))
            manager.speak(text, **playback)
        self.plugin._speak = speak
        self.plugin._process_output(**item)
        manager.remote_tts.speak.assert_not_called()

    def test_cancel_during_remote_synthesis_reports_zero_immediately(self):
        from plugins.outputs.tts import OpenAICompatibleTTS
        remote = OpenAICompatibleTTS.__new__(OpenAICompatibleTTS)
        entered, release = threading.Event(), threading.Event()
        def synthesize(text):
            entered.set()
            release.wait(5)
            return None, 48000
        remote.synthesize = synthesize
        remote.play_audio_data = Mock()
        self.plugin._speak = lambda text, cancelled, begin_playback: remote.speak(
            text, should_stop=cancelled, begin_playback=begin_playback)
        worker = threading.Thread(target=self.plugin._process_output, kwargs=self.dequeue())
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertEqual(self.plugin.on_cancel('T', {}), TurnEdit('m1', ''))
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        remote.play_audio_data.assert_not_called()


class TestChatTimeout(unittest.TestCase):
    def serve(self, stall):
        """Local HTTP server: stalls after the headers, or sends a short full body."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                body = b'' if stall else b'{"ok": true}'
                self.send_response(200)
                self.send_header('Content-Length', str(1 if stall else len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                release.wait(5)  # Stalling: no body bytes or EOF until the test is over.

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        def stop():
            release.set()
            server.shutdown()
            server.server_close()
            server_thread.join()
        self.addCleanup(stop)
        return f"http://127.0.0.1:{server.server_port}/chat"

    @staticmethod
    def without_urllib3_shutdown():
        """Make urllib3 2.3+ look like 1.26, which has fileno() but no shutdown()."""
        from urllib3.response import HTTPResponse
        # create=True: urllib3 before 2.3 has no shutdown() to patch out
        return patch.object(HTTPResponse, 'shutdown', None, create=True)

    @unittest.skipIf(sys.platform == 'win32', "Windows doesn't wake a blocked recv() on shutdown")
    def test_cancel_releases_a_stalled_body_reader(self):
        from contextlib import nullcontext
        from core.anthropic_llm_interface import AnthropicLLMInterface
        from core.llm_interface import LLMInterface
        from core.turn import CancelToken

        url = self.serve(stall=True)
        for old_urllib3 in (False, True):
            for provider in (LLMInterface, AnthropicLLMInterface):
                for streaming in (True, False):
                    with self.subTest(old_urllib3=old_urllib3, provider=provider.__name__,
                                      streaming=streaming),                             (self.without_urllib3_shutdown() if old_urllib3 else nullcontext()):
                        api = provider(api_url=url, system_prompt="Test")
                        api.api_key = None
                        manager = ConversationManager(api)
                        turn = TurnState("turn", [], HistoryMessage(role="user", content="hi"))
                        token = CancelToken()
                        worker = threading.Thread(target=lambda: list(
                            manager.run_turn(turn, streaming=streaming, cancel_token=token)))
                        worker.start()
                        self.assertTrue(wait_until(lambda: token._interrupt is not None))
                        token.cancel("stop")
                        worker.join(1)
                        self.assertFalse(worker.is_alive())
                        self.assertIsNone(token._interrupt)

    def test_interrupt_after_body_drained_is_harmless(self):
        # urllib3 2.3+ raises RuntimeError from shutdown() once the connection
        # is released; the fallback's duplicate outlives urllib3's close.
        import requests
        from contextlib import ExitStack, nullcontext
        from core.llm_interface import _body_read_interrupter

        url = self.serve(stall=False)
        for old_urllib3 in (False, True):
            with self.subTest(old_urllib3=old_urllib3),                     (self.without_urllib3_shutdown() if old_urllib3 else nullcontext()),                     requests.post(url, json={}, stream=True, timeout=5) as response,                     ExitStack() as cleanup:
                interrupt = _body_read_interrupter(response.raw, cleanup)
                self.assertIsNotNone(interrupt)
                self.assertEqual(response.json(), {"ok": True})
                interrupt()  # Must not raise

    def test_failing_interrupt_never_fails_a_cancel(self):
        from core.turn import CancelToken

        def broken():
            raise RuntimeError("boom")

        token = CancelToken()
        token.set_interrupt(broken)
        token.cancel("stop")  # Must not raise
        self.assertTrue(token.cancelled)
        token.set_interrupt(broken)  # Registering after cancel runs it at once; must not raise

    def test_both_providers_bound_streaming_and_complete_requests(self):
        import requests
        from core.anthropic_llm_interface import AnthropicLLMInterface
        from core.llm_interface import LLMInterface
        for provider in (LLMInterface, AnthropicLLMInterface):
            for streaming in (True, False):
                with self.subTest(provider=provider.__name__, streaming=streaming):
                    api = provider(system_prompt="Test")
                    with patch('requests.post', side_effect=requests.Timeout) as post:
                        with self.assertRaises(requests.Timeout):
                            list(api.query("test", streaming=streaming))
                    self.assertEqual(post.call_args.kwargs['timeout'],
                                     (10.0, config.network.read_timeout_seconds))


class TestCancelTriggers(unittest.TestCase):
    """Things that cancel a turn, and how outputs react."""

    class FakeEngine:
        def __init__(self):
            self.cancels = []

        def cancel_turn(self, reason=""):
            self.cancels.append(reason)

        def has_endpoint(self, *args):
            return False

        def register_endpoint(self, *args):
            pass

    class FakeServer:
        def __init__(self):
            self.messages = []
            self.marks = []

        def broadcast(self, message):
            self.messages.append(message)

        def record_mark(self, message_id, heard_text):
            self.marks.append((message_id, heard_text))

    def test_web_output_only_reports_cancel_for_open_reply(self):
        from plugins.outputs.web_output_plugin import WebOutputPlugin
        server = self.FakeServer()
        plugin = WebOutputPlugin(self.FakeEngine(), server)

        plugin.output_chunk("done", {'message_id': 'm1'}, is_final=True)
        plugin.on_cancel('t1', {})
        self.assertNotIn("cancelled", [m['type'] for m in server.messages])

        plugin.output_chunk("half", {'message_id': 'm2'}, is_final=False)
        plugin.on_cancel('t2', {})
        self.assertEqual(server.messages[-1], {"type": "cancelled", "turn_id": "t2"})

        plugin.on_turn_edited('t2', 'm2', "ha")
        self.assertEqual(server.marks, [('m2', "ha")])

    def test_web_stop_button_cancels(self):
        from plugins.inputs.web.web_plugin import WebInputPlugin
        engine = self.FakeEngine()
        plugin = WebInputPlugin.__new__(WebInputPlugin)  # Skip creating a real server
        plugin.engine = engine
        plugin._on_control("cancel")
        self.assertEqual(len(engine.cancels), 1)

    def test_voice_barge_in_on_ptt_and_button_wake(self):
        from plugins.inputs.voice.voice_plugin import VoiceInputPlugin

        class Vad:
            def reset(self):
                pass

        engine = self.FakeEngine()
        voice = VoiceInputPlugin(engine)
        voice.vad_processor = Vad()

        voice._on_ptt_started({})
        self.assertEqual(engine.cancels, ["barge-in: push-to-talk"])

        voice.state = "WAITING"
        voice._on_wake_requested({'source': 'button'})
        self.assertEqual(engine.cancels[-1], "barge-in: button wake")

        voice.state = "WAITING"
        voice.barge_in = False
        voice._on_ptt_started({})
        self.assertEqual(len(engine.cancels), 2)


if __name__ == '__main__':
    unittest.main()
