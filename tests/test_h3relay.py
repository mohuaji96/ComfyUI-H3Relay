"""Offline tests for the chain engine.

No ComfyUI, no GPU, no aiohttp: every outside edge is replaced with a stand-in, so the
race conditions the 1.2.1 rework exists for can be forced on purpose — a save that
fails between "id on disk" and "queue answered", a queue that answers nothing, a stop
that lands while the graph is being queued.

Run:  python -m unittest discover -s tests -v
"""

import asyncio
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
PKG = os.path.join(PLUGIN, "h3relay")

if "h3relay" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "h3relay", os.path.join(PKG, "__init__.py"), submodule_search_locations=[PKG])
    module = importlib.util.module_from_spec(spec)
    sys.modules["h3relay"] = module
    spec.loader.exec_module(module)

from h3relay import graph, runner, store  # noqa: E402


def plan(count=2, references=("a.png",)):
    return [{"prompt": "p%d" % index, "params": {}, "references": list(references), "seed": index}
            for index in range(1, count + 1)]


class Scratch(unittest.TestCase):
    """A throwaway chains folder for every test."""

    def setUp(self) -> None:
        self.folder = tempfile.mkdtemp(prefix="h3r-test-")
        self.out = os.path.join(self.folder, "output")
        self.inp = os.path.join(self.folder, "input")
        os.makedirs(self.out)
        os.makedirs(self.inp)
        self.patches = [
            mock.patch.object(store.config, "CHAINS_PATH", self.folder),
            mock.patch.object(runner.config, "CHAINS_PATH", self.folder),
            mock.patch.object(runner.config, "output_dir", lambda: self.out),
            mock.patch.object(runner.config, "input_dir", lambda: self.inp),
            mock.patch.object(graph.config, "input_dir", lambda: self.inp),
        ]
        for patch in self.patches:
            patch.start()
        # The footer numbers are cached for a few seconds; a fresh folder must not
        # inherit the previous test's answer.
        store.invalidate()

    def tearDown(self) -> None:
        for patch in reversed(self.patches):
            patch.stop()
        shutil.rmtree(self.folder, ignore_errors=True)

    def case(self):
        """A runner that already loaded these records; load() would refill from disk."""
        case = runner.Runner()
        case._loaded = True
        return case

    def record(self, chain_id="c1", count=2, **extra):
        record = store.new_record(chain_id, "itv_h3_mobile_r2v", "x", plan(count),
                                  {"auto": True, "prefix": "pp"}, {})
        record.update(extra)
        return record


class StoreTests(Scratch):
    def test_new_record_carries_schema_and_intents(self):
        record = self.record()
        self.assertEqual(record["schemaVersion"], store.SCHEMA_VERSION)
        self.assertFalse(record["needsReview"])
        self.assertFalse(record["cancelRequested"])
        self.assertFalse(record["pauseRequested"])
        self.assertFalse(record["stopRequested"])

    def test_legacy_record_is_migrated_in_memory_and_left_on_disk(self):
        legacy = {"chainId": "old", "segments": 1, "state": "done", "currentSegment": 1,
                  "segs": [{"index": 1, "state": "done"}], "plan": plan(1)}
        path = os.path.join(self.folder, "old.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(legacy, handle)
        before = os.path.getsize(path)

        record, problem = store.read("old")
        self.assertIsNone(problem)
        self.assertEqual(record["schemaVersion"], store.SCHEMA_VERSION)
        self.assertIn("needsReview", record)
        self.assertIsNone(record["segs"][0]["videoType"])
        self.assertEqual(os.path.getsize(path), before, "reading must not rewrite the file")

    def test_corrupt_record_is_reported_and_kept(self):
        path = os.path.join(self.folder, "broken.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        record, problem = store.read("broken")
        self.assertIsNone(record)
        self.assertEqual(problem, store.CORRUPT)
        self.assertEqual(store.problems(), [{"chainId": "broken", "problem": store.CORRUPT}])
        self.assertTrue(os.path.exists(path), "a corrupt record must never be deleted")

    def test_newer_schema_is_refused_not_downgraded(self):
        path = os.path.join(self.folder, "future.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"chainId": "future", "schemaVersion": store.SCHEMA_VERSION + 1}, handle)
        record, problem = store.read("future")
        self.assertIsNone(record)
        self.assertEqual(problem, store.SCHEMA)

    def test_delete_removes_only_the_named_record(self):
        store.save(self.record("one"))
        store.save(self.record("two"))
        self.assertTrue(store.delete("one"))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "one.json")))
        self.assertTrue(os.path.exists(os.path.join(self.folder, "two.json")))
        self.assertFalse(store.delete("one"))

    def test_problems_and_usage_are_not_rescanned_on_every_poll(self):
        # The sidebar asks /h3relay/info every two seconds, and that route carries both
        # of these. Uncounted, each poll walked the folder twice, per file stat included,
        # on the same loop that writes the segments.
        store.save(self.record("one"))
        with mock.patch.object(store, "scan_safe", wraps=store.scan_safe) as scanned:
            for _ in range(3):
                store.problems()
        self.assertEqual(scanned.call_count, 1, "problems() rescans on every call")

    def test_a_delete_is_visible_before_the_cache_expires(self):
        path = os.path.join(self.folder, "broken.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        self.assertTrue(store.problems())
        self.assertTrue(store.delete("broken"))
        self.assertEqual(store.problems(), [], "a deleted record is still listed")

    def test_saved_bytes_show_up_and_leave_with_the_record(self):
        store.save(self.record("one"))
        self.assertGreater(store.usage_bytes(), 0)
        store.delete("one")
        self.assertEqual(store.usage_bytes(), 0, "a deleted record still counts")

    def test_the_cache_does_not_outlive_its_window(self):
        self.assertEqual(store.problems(), [])
        with open(os.path.join(self.folder, "late.json"), "w", encoding="utf-8") as handle:
            handle.write("{not json")
        self.assertEqual(store.problems(), [], "inside the window the old answer is kept")
        with mock.patch.object(store, "CACHE_SECONDS", 0):
            self.assertTrue(store.problems(), "the cache never expires")

    def test_summary_shape(self):
        record = store.save(self.record())
        short = store.summary(record)
        self.assertNotIn("segments", short)
        self.assertEqual(short["of"], 2)
        for key in ("cancelRequested", "needsReview", "pauseRequested", "stopRequested", "schemaVersion", "promptId"):
            self.assertIn(key, short)
        record["segs"][0]["promptId"] = "p123"
        self.assertEqual(store.summary(record)["promptId"], "p123")
        full = store.summary(record, with_segments=True)
        self.assertEqual(len(full["segments"]), 2)


class TimeoutTests(Scratch):
    def test_bad_policy_does_not_raise(self):
        for policy in ([], "text", {"segmentTimeoutSec": "soon"}, {"segmentTimeoutSec": None},
                       {"segmentTimeoutSec": float("nan")}, {"segmentTimeoutSec": float("inf")},
                       {"segmentTimeoutSec": 0}, {"segmentTimeoutSec": -5}):
            self.assertEqual(runner._timeout_seconds({"policy": policy}),
                             runner.DEFAULT_SEGMENT_TIMEOUT, policy)

    def test_timeout_is_bounded(self):
        self.assertEqual(runner._timeout_seconds({"policy": {"segmentTimeoutSec": 600}}), 600.0)
        self.assertEqual(runner._timeout_seconds({"policy": {"segmentTimeoutSec": 1}}),
                         runner.MIN_SEGMENT_TIMEOUT)
        self.assertEqual(runner._timeout_seconds({"policy": {"segmentTimeoutSec": 10 ** 9}}),
                         runner.MAX_SEGMENT_TIMEOUT)


class GraphGateTests(Scratch):
    def still_image(self):
        return {"1": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x", "images": ["2", 0]}},
                "2": {"class_type": "LoadImage", "inputs": {"image": "h3relay_tail"}}}

    def video(self, image="h3relay_tail"):
        return {"1": {"class_type": "VHS_VideoCombine", "inputs": {"filename_prefix": "x"}},
                "2": {"class_type": "LoadImage", "inputs": {"image": image}}}

    def test_saver_that_writes_a_still_is_refused(self):
        problems = graph.precheck(self.still_image(), 1)
        self.assertTrue(any("no video output" in item for item in problems), problems)

    def test_video_saver_is_accepted(self):
        with open(os.path.join(self.inp, "first.png"), "wb") as handle:
            handle.write(b"x")
        self.assertEqual(graph.precheck(self.video("first.png"), 1), [])

    def test_placeholder_outside_an_image_loader_is_refused(self):
        body = self.video("first.png")
        body["3"] = {"class_type": "PrimitiveString", "inputs": {"value": graph.TAIL_PLACEHOLDER}}
        problems = graph.precheck(body, 2)
        self.assertTrue(any("image input" in item for item in problems), problems)

    def test_two_placeholders_are_refused(self):
        body = self.video()
        body["3"] = {"class_type": "LoadImage", "inputs": {"image": graph.TAIL_PLACEHOLDER}}
        problems = graph.precheck(body, 2)
        self.assertTrue(any("exactly one" in item for item in problems), problems)

    def test_continuing_segment_needs_a_placeholder(self):
        problems = graph.precheck(self.video("first.png"), 2)
        self.assertTrue(any("no h3relay_tail slot" in item for item in problems), problems)

    def test_a_segment_that_starts_from_its_own_picture_needs_no_placeholder(self):
        """no_tail and manual_video bring their own opening frame; a tail would be unused."""
        with open(os.path.join(self.inp, "first.png"), "wb") as handle:
            handle.write(b"x")
        for mode in (graph.TRANSITION_NONE, graph.TRANSITION_MANUAL):
            self.assertEqual(graph.precheck(self.video("first.png"), 2, "first.png", mode), [],
                             mode)

    def test_a_segment_that_starts_from_its_own_picture_refuses_a_placeholder(self):
        """Leaving the placeholder in would fill the opener with the previous tail."""
        for mode in (graph.TRANSITION_NONE, graph.TRANSITION_MANUAL):
            problems = graph.precheck(self.video(), 2, None, mode)
            self.assertTrue(any("still carries" in item for item in problems), (mode, problems))

    def test_an_unknown_transition_is_read_as_the_old_behaviour(self):
        """Chains written before the field existed must run exactly as they did."""
        self.assertEqual(graph.transition_of({"params": {}}), graph.TRANSITION_AUTO)
        self.assertEqual(graph.transition_of({}), graph.TRANSITION_AUTO)
        self.assertEqual(graph.transition_of({"params": {"transition": "nonsense"}}),
                         graph.TRANSITION_AUTO)
        self.assertEqual(graph.transition_of({"params": {"transition": graph.TRANSITION_NONE}}),
                         graph.TRANSITION_NONE)

    def test_inject_fills_only_loaders(self):
        body = self.video()
        body["3"] = {"class_type": "PrimitiveString", "inputs": {"value": "keep me"}}
        filled = graph.inject_tail(body, "tail.png")
        self.assertEqual(filled["2"]["inputs"]["image"], "tail.png")
        self.assertEqual(filled["3"]["inputs"]["value"], "keep me")

    def test_paths_outside_the_input_folder_are_refused(self):
        with open(os.path.join(self.inp, "ok.png"), "wb") as handle:
            handle.write(b"x")
        self.assertIsNone(graph.outside_input("ok.png"))
        self.assertIsNone(graph.outside_input("ok.png".replace("/", os.sep)))
        for name in ("../ok.png", "sub/../../ok.png", os.path.join(self.inp, "ok.png"),
                     "C:/Windows/win.ini", "", "missing.png", "."):
            self.assertIsNotNone(graph.outside_input(name), name)


class FailClosedTests(Scratch):
    def test_no_submit_when_the_intent_cannot_be_written(self):
        case = self.case()
        record = self.record()
        case.records[record["chainId"]] = record
        calls = []

        async def fake_submit(prompt, prompt_id=None):
            calls.append(prompt_id)
            return prompt_id

        with mock.patch.object(store, "save", side_effect=OSError("disk full")), \
                mock.patch.object(runner, "submit", fake_submit):
            asyncio.run(case._run(record))

        self.assertEqual(calls, [], "the graph reached the queue without a record on disk")
        self.assertEqual(record["state"], store.FAILED)
        self.assertTrue(record["storageFailed"])
        self.assertTrue(record["needsReview"])
        self.assertEqual(record["segs"][0]["state"], runner.SEG_FAILED)

    def test_submit_that_cannot_be_recorded_is_cancelled(self):
        case = self.case()
        record = self.record()
        case.records[record["chainId"]] = record
        cancelled = []

        async def fake_submit(prompt, prompt_id=None, client_id=None):
            return prompt_id

        real_save = store.save
        calls = {"n": 0}

        def flaky_save(rec):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise OSError("disk full")
            return real_save(rec)

        with mock.patch.object(store, "save", flaky_save), \
                mock.patch.object(runner, "submit", fake_submit), \
                mock.patch.object(case, "_cancel", lambda pid: cancelled.append(pid)):
            asyncio.run(case._run(record))

        self.assertEqual(len(cancelled), 1, "the queued prompt was left running unrecorded")
        self.assertTrue(record["storageFailed"])


class WaitTests(Scratch):
    """The wait loop reads the queue through `_queue_spot`, so a stand-in answers there.

    `live` in these tests keeps meaning what it always did — PRESENT / ABSENT /
    UNKNOWN — because that is the question the assertions are about. PRESENT is
    translated to "on the card"; a test that needs a queued prompt says so directly.
    """

    def wait(self, case, record, seq_history, seq_live, **patches):
        history = list(seq_history)
        live = list(seq_live)

        def fake_history(prompt_id):
            return history.pop(0) if history else (runner.ABSENT, None)

        def fake_spot(prompt_id):
            value = live.pop(0) if live else runner.ABSENT
            return runner.SPOT_RUNNING if value == runner.PRESENT else value

        clock = patches.get("clock") or runner._now

        with mock.patch.object(runner, "_history", fake_history), \
                mock.patch.object(runner, "_queue_spot", fake_spot), \
                mock.patch.object(runner, "_now", clock), \
                mock.patch.object(runner, "POLL_SECONDS", 0), \
                mock.patch.object(runner, "LOST_GRACE_SECONDS", patches.get("lost", -1.0)), \
                mock.patch.object(runner, "UNREADABLE_GRACE_SECONDS", patches.get("unreadable", -1.0)):
            return asyncio.run(case._wait(record, record["segs"][0]))

    def test_success_and_error(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        self.assertEqual(self.wait(case, record, [(runner.FOUND, {"status": {"status_str": "success"}})], []),
                         "success")
        self.assertEqual(self.wait(case, record, [(runner.FOUND, {"status": {"status_str": "error"}})], []),
                         "error")

    def test_unreadable_never_counts_as_lost(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        outcome = self.wait(case, record,
                            [(runner.UNKNOWN, None), (runner.UNKNOWN, None)],
                            [runner.UNKNOWN, runner.UNKNOWN])
        self.assertEqual(outcome, "unreadable")

    def test_confident_absence_is_lost(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        outcome = self.wait(case, record,
                            [(runner.ABSENT, None), (runner.ABSENT, None)],
                            [runner.ABSENT, runner.ABSENT])
        self.assertEqual(outcome, "lost")

    def test_cancel_is_only_settled_when_the_queue_agrees(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["cancelRequested"] = True
        record["segs"][0]["promptId"] = "p1"
        self.assertEqual(self.wait(case, record, [], [runner.PRESENT, runner.ABSENT]), "cancelled")


class SplitTimerTests(WaitTests):
    """Two clocks: generating time against the segment timeout, queueing time separately.

    1.3.7 started one wall clock at submit, so a segment that waited an hour behind
    someone else's job and then rendered for three minutes was cancelled as a segment
    that "did not finish within 60 minutes" — and the panel had spent that hour saying
    it was generating.
    """

    def clock(self, step=60.0):
        ticks = {"now": 0.0}

        def tick():
            value = ticks["now"]
            ticks["now"] += step
            return value
        return tick

    def test_queueing_never_counts_against_the_segment_timeout(self):
        case = self.case()
        record = self.record(policy={"segmentTimeoutSec": 60, "queueTimeoutSec": 0})
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        # Six looks at a queued prompt, one minute apart: six minutes' worth of polls
        # against a one-minute timeout, and the segment has not started yet.
        outcome = self.wait(
            case, record,
            [(runner.ABSENT, None)] * 6 + [(runner.FOUND, {"status": {"status_str": "success"}})],
            [runner.SPOT_QUEUED] * 6,
            clock=self.clock())
        self.assertEqual(outcome, "success")

    def test_generating_time_still_times_out(self):
        case = self.case()
        record = self.record(policy={"segmentTimeoutSec": 60, "queueTimeoutSec": 0})
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        outcome = self.wait(case, record, [], [runner.SPOT_RUNNING] * 6, clock=self.clock())
        self.assertEqual(outcome, "timeout")

    def test_queue_limit_is_its_own_verdict(self):
        case = self.case()
        record = self.record(policy={"segmentTimeoutSec": 3600, "queueTimeoutSec": 120})
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        outcome = self.wait(case, record, [], [runner.SPOT_QUEUED] * 6, clock=self.clock())
        self.assertEqual(outcome, "queue_timeout")

    def test_the_split_is_published_for_the_phone(self):
        case = self.case()
        record = self.record(policy={"segmentTimeoutSec": 3600, "queueTimeoutSec": 0})
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        self.wait(case, record,
                  [(runner.ABSENT, None)] * 3 + [(runner.FOUND, {"status": {"status_str": "success"}})],
                  [runner.SPOT_QUEUED] * 3, clock=self.clock())
        self.assertGreaterEqual(record["queuedSec"], 120)
        self.assertEqual(record["runningSec"], 0)

    def test_zero_queue_timeout_means_no_limit(self):
        self.assertIsNone(runner._queue_timeout_seconds({"policy": {"queueTimeoutSec": 0}}))
        self.assertEqual(runner._queue_timeout_seconds({"policy": {}}),
                         runner.DEFAULT_QUEUE_TIMEOUT)
        self.assertEqual(runner._queue_timeout_seconds({"policy": {"queueTimeoutSec": "soon"}}),
                         runner.DEFAULT_QUEUE_TIMEOUT)
        self.assertEqual(runner._queue_timeout_seconds({"policy": {"queueTimeoutSec": 10 ** 9}}),
                         runner.MAX_QUEUE_TIMEOUT)

    def test_a_queue_timeout_is_named_and_never_cancels_a_segment(self):
        case = self.case()
        record = self.record()
        seg = record["segs"][0]
        seg["promptId"] = "p1"
        queue = FakeQueue()
        with mock.patch.object(runner, "_queue", lambda: queue), \
                mock.patch.object(runner, "_queue_spot", lambda prompt_id: runner.ABSENT):
            self.assertTrue(case._dequeue("p1"))
        # Withdrawal only ever touches the waiting list — no interrupt is issued.
        self.assertEqual(queue.interrupted, [])
        self.assertEqual(len(queue.deleted), 1)
        case._fail(record, seg, "waited 24 hours and never started", code="queue_timeout")
        self.assertEqual(record["errorCode"], "queue_timeout")
        self.assertEqual(store.summary(record)["errorCode"], "queue_timeout")


class FakeQueue:
    """A queue that accepts both interruption calls and forgets them."""

    def __init__(self):
        self.interrupted = []
        self.deleted = []

    def interrupt_if_running(self, prompt_id):
        self.interrupted.append(prompt_id)
        return True

    def delete_queue_item(self, predicate):
        self.deleted.append(predicate)
        return True


class CancelTests(Scratch):
    def test_unconfirmed_cancel_keeps_the_request(self):
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        with mock.patch.object(runner, "_live", lambda pid: runner.PRESENT), \
                mock.patch.object(runner, "_queue", lambda: (_ for _ in ()).throw(RuntimeError("no queue"))):
            outcome = case.stop(record["chainId"], True)
        self.assertEqual(outcome["state"], store.RUNNING)
        self.assertTrue(outcome["cancelRequested"])
        self.assertIn("cancelOutcome", outcome)

    def test_confirmed_cancel_settles_immediately(self):
        """Gone from the queue *and* absent from the history is the whole verdict."""
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        with mock.patch.object(runner, "_queue", FakeQueue), \
                mock.patch.object(runner, "_history", lambda pid: (runner.ABSENT, None)), \
                mock.patch.object(runner, "_live", lambda pid: runner.ABSENT):
            outcome = case.stop(record["chainId"], True)
        self.assertEqual(outcome["state"], store.STOPPED)
        self.assertFalse(outcome["cancelRequested"])
        self.assertEqual(outcome["segs"][0]["state"], runner.SEG_STOPPED)

    def test_cancel_does_not_settle_when_the_history_cannot_be_read(self):
        """The queue no longer holding it is not proof: it may have just succeeded."""
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        with mock.patch.object(runner, "_queue", FakeQueue), \
                mock.patch.object(runner, "_history", lambda pid: (runner.UNKNOWN, None)), \
                mock.patch.object(runner, "_live", lambda pid: runner.ABSENT):
            outcome = case.stop(record["chainId"], True)
        self.assertEqual(outcome["state"], store.RUNNING)
        self.assertTrue(outcome["cancelRequested"])
        self.assertTrue(outcome["cancelOutcome"]["unknown"])
        self.assertFalse(outcome["cancelOutcome"]["confirmed"])

    def test_soft_stop_during_generation_waits_for_the_segment(self):
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        outcome = case.stop(record["chainId"])
        self.assertEqual(outcome["state"], store.RUNNING)
        self.assertTrue(outcome["stopRequested"])


class ResumeTests(Scratch):
    def test_interrupted_segments_go_back_to_queued(self):
        case = self.case()
        record = store.save(self.record(count=2))
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_SUBMITTING, "promptId": "p1"})
        record["segs"][1].update({"state": runner.SEG_EXTRACTING, "promptId": "p2"})
        store.save(record)
        case._loaded = False
        with mock.patch.object(case, "ensure_started", lambda: None):
            case.resume_all()
        loaded = case.get(record["chainId"])
        self.assertEqual(loaded["state"], store.QUEUED)
        self.assertEqual(loaded["segs"][0]["state"], runner.SEG_QUEUED)
        self.assertTrue(loaded["segs"][0]["needsReconcile"])
        self.assertEqual(loaded["segs"][1]["state"], runner.SEG_QUEUED)


class RemovalTests(Scratch):
    def test_running_chain_cannot_be_deleted(self):
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        outcome = case.forget(record["chainId"])
        self.assertEqual(outcome, {"removed": False, "reason": "still_running"})
        self.assertTrue(os.path.exists(os.path.join(self.folder, "c1.json")))

    def test_delete_keeps_videos_unless_asked(self):
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        video = os.path.join(self.out, "film.mp4")
        with open(video, "wb") as handle:
            handle.write(b"v")
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "film.mp4",
                                  "videoName": "film.mp4", "videoSubfolder": "", "videoType": "output"})

        outcome = case.forget(record["chainId"])
        self.assertTrue(outcome["removed"])
        self.assertTrue(os.path.exists(video))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "c1.json")))

    def test_delete_with_outputs_only_touches_the_output_folder(self):
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        inside = os.path.join(self.out, "film.mp4")
        outside = os.path.join(self.folder, "keep.mp4")
        for path in (inside, outside):
            with open(path, "wb") as handle:
                handle.write(b"v")
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "../keep.mp4"})
        outcome = case.forget(record["chainId"], True)
        self.assertTrue(outcome["removed"])
        self.assertTrue(os.path.exists(outside), "a file outside the output folder was deleted")
        self.assertTrue(outcome["skipped"])


class ResultsTests(Scratch):
    def test_temp_files_resolve_in_the_temp_folder(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        temp = os.path.join(os.path.dirname(self.out), "temp")
        os.makedirs(temp, exist_ok=True)
        with open(os.path.join(temp, "clip.mp4"), "wb") as handle:
            handle.write(b"video-bytes")
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "clip.mp4",
                                  "videoName": "clip.mp4", "videoSubfolder": "",
                                  "videoType": "temp"})
        payload = case.results(record["chainId"])
        row = payload["files"][0]
        self.assertEqual(row["type"], "temp")
        self.assertTrue(row["sizeKnown"])
        self.assertEqual(row["bytes"], len(b"video-bytes"))

    def test_missing_file_is_reported_as_unknown_size(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "gone.mp4",
                                  "videoName": "gone.mp4", "videoSubfolder": "",
                                  "videoType": "output"})
        row = case.results(record["chainId"])["files"][0]
        self.assertFalse(row["sizeKnown"])
        self.assertIsNone(row["bytes"])


class MigrationTests(Scratch):
    def test_first_rewrite_of_a_legacy_record_keeps_a_copy(self):
        legacy = {"chainId": "old", "segments": 1, "state": "done", "currentSegment": 1,
                  "segs": [{"index": 1, "state": "done"}], "plan": plan(1)}
        with open(os.path.join(self.folder, "old.json"), "w", encoding="utf-8") as handle:
            json.dump(legacy, handle)
        record, _ = store.read("old")
        store.save(record)
        copy = os.path.join(self.folder, store.BACKUP_DIR, "old.json")
        self.assertTrue(os.path.isfile(copy), "a 1.2.0 record was rewritten with no copy kept")
        with open(copy, encoding="utf-8") as handle:
            self.assertNotIn("schemaVersion", handle.read(), "the copy is not the original")
        store.save(record)
        self.assertTrue(os.path.isfile(copy))


class ResumeFailClosedTests(Scratch):
    def test_resume_that_cannot_be_recorded_does_not_start(self):
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.PAUSED
        with mock.patch.object(store, "save", side_effect=OSError("read-only")):
            outcome = case.resume(record["chainId"])
        self.assertEqual(outcome["state"], store.FAILED)
        self.assertTrue(outcome["storageFailed"])
        self.assertEqual(outcome["errorCode"], "storage_unavailable")
        self.assertTrue(store.summary(outcome)["storageFailed"])


class ApiTests(Scratch):
    class Request:
        def __init__(self, body, query=None, match=None):
            self._body = body
            self.can_read_body = True
            self.content_length = 1 if body is not None else 0
            self.query = query or {}
            self.match_info = match or {}

        async def json(self):
            return self._body

    def setUp(self):
        super().setUp()
        from h3relay import api
        self.api = api
        self.patches.append(mock.patch.object(api.config, "enabled", lambda: True))
        for patch in self.patches[len(self.patches) - 1:]:
            patch.start()

    def tearDown(self):
        super().tearDown()

    def body(self, response):
        return json.loads(response.text)

    def test_unknown_action_is_refused_by_name(self):
        response = asyncio.run(self.api.chain_control(
            self.Request(None, match={"action": "restart", "chain_id": "c1"})))
        self.assertEqual(response.status, 400)
        self.assertEqual(self.body(response)["error"], "unsupported_action")

    def test_cancel_current_must_be_a_boolean(self):
        response = asyncio.run(self.api.chain_control(
            self.Request({"cancelCurrent": "yes"}, match={"action": "stop", "chain_id": "c1"})))
        self.assertEqual(response.status, 400)
        self.assertEqual(self.body(response)["error"], "bad_cancel")

    def test_segments_true_is_not_a_number(self):
        response = asyncio.run(self.api.create_chain(self.Request({
            "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": True,
            "plan": [{"prompt": "a"}], "numbering": {"prefix": "x"}})))
        self.assertEqual(response.status, 400)
        self.assertEqual(self.body(response)["error"], "bad_segments")

    def test_non_string_reference_names_are_refused(self):
        response = asyncio.run(self.api.create_chain(self.Request({
            "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
            "plan": [{"prompt": "a", "references": [{"file": "a.png"}]}],
            "numbering": {"prefix": "x"}})))
        self.assertEqual(response.status, 400)
        self.assertEqual(self.body(response)["error"], "bad_plan")

    def test_legacy_record_is_matched_on_the_old_hash_and_upgraded(self):
        open(os.path.join(self.inp, "a.png"), "wb").close()
        stored = self.record("c1", count=1)
        stored["plan"] = [{"prompt": "p1", "params": {}, "references": ["a.png"],
                           "seed": 1, "startImage": None, "graph": None}]
        stored["planHash"] = self.api._legacy_digest(stored["plan"])
        stored["planHashVersion"] = 1
        patches = [mock.patch.object(self.api.runner.RUNNER, "records", {"c1": stored}),
                   mock.patch.object(self.api.runner.RUNNER, "_loaded", True)]
        for patch in patches:
            patch.start()
        try:
            response = asyncio.run(self.api.create_chain(self.Request({
                "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
                "plan": [{"prompt": "p1", "references": ["a.png"], "seed": 1}],
                "numbering": {"prefix": "pp"}})))
            self.assertEqual(response.status, 200, response.text)
            self.assertTrue(self.body(response)["duplicate"])
            self.assertEqual(stored["planHashVersion"], self.api.PLAN_DIGEST_VERSION)
        finally:
            for patch in patches:
                patch.stop()

    def test_same_id_with_a_different_plan_is_a_clash(self):
        stored = self.record("c1")
        stored["planHash"] = "a-different-plan"
        stored["planHashVersion"] = self.api.PLAN_DIGEST_VERSION
        self.patches.append(mock.patch.object(self.api.runner.RUNNER, "records", {"c1": stored}))
        self.patches.append(mock.patch.object(self.api.runner.RUNNER, "_loaded", True))
        for patch in self.patches[-2:]:
            patch.start()
        try:
            response = asyncio.run(self.api.create_chain(self.Request({
                "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
                "plan": [{"prompt": "different"}], "numbering": {"prefix": "x"}})))
            self.assertEqual(response.status, 409)
            self.assertEqual(self.body(response)["error"], "duplicate_mismatch")
        finally:
            for patch in self.patches[-2:]:
                patch.stop()
            del self.patches[-2:]


class RestartJudgementTests(Scratch):
    """What an inherited prompt id means once ComfyUI's in-memory history is gone."""

    def judge(self, seg, history, live):
        case = self.case()
        record = self.record()
        with mock.patch.object(runner, "_history", lambda pid: history), \
                mock.patch.object(runner, "_live", lambda pid: live):
            return case._resolve_restart(record, seg)

    def test_acknowledged_prompt_that_vanished_is_resubmitted_once(self):
        seg = {"state": runner.SEG_QUEUED, "promptId": "p1", "receipted": True}
        self.assertEqual(self.judge(seg, (runner.ABSENT, None), runner.ABSENT), "resubmit")

    def test_second_judgement_refuses_to_resubmit(self):
        seg = {"state": runner.SEG_QUEUED, "promptId": "p1", "receipted": True,
               "restartResubmits": runner.MAX_RESTART_RESUBMITS}
        self.assertEqual(self.judge(seg, (runner.ABSENT, None), runner.ABSENT), "unknown")

    def test_prompt_still_queued_is_waited_on(self):
        seg = {"state": runner.SEG_RUNNING, "promptId": "p1", "receipted": True}
        self.assertEqual(self.judge(seg, (runner.ABSENT, None), runner.PRESENT), "wait")

    def test_unacknowledged_submit_is_never_guessed(self):
        seg = {"state": runner.SEG_QUEUED, "promptId": "p1", "receipted": False,
               "needsReconcile": True}
        self.assertEqual(self.judge(seg, (runner.ABSENT, None), runner.ABSENT), "unknown")

    def test_unreadable_queue_holds_the_judgement(self):
        seg = {"state": runner.SEG_RUNNING, "promptId": "p1", "receipted": True}
        self.assertEqual(self.judge(seg, (runner.UNKNOWN, None), runner.UNKNOWN), "wait")

    def test_restart_check_leaves_the_segment_pending_after_resubmit(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record.update({"state": store.QUEUED, "restartCheck": True, "currentSegment": 1})
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1",
                                  "receipted": True})
        submitted = []

        async def fake_submit(prompt, prompt_id, client_id=None):
            submitted.append(prompt_id)
            raise runner.SubmitError("stop here")

        with mock.patch.object(runner, "_history", lambda pid: (runner.ABSENT, None)), \
                mock.patch.object(runner, "_live", lambda pid: runner.ABSENT), \
                mock.patch.object(runner, "submit", fake_submit):
            asyncio.run(case._run(record))
        self.assertFalse(record["restartCheck"])
        self.assertEqual(record["segs"][0]["restartResubmits"], 1)
        self.assertEqual(len(submitted), 1, "the segment was not sent exactly once again")


class CancelHonestyTests(WaitTests):
    """A stop asked for too late must not relabel a finished segment."""

    def test_history_wins_over_a_pending_cancel(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["cancelRequested"] = True
        record["segs"][0]["promptId"] = "p1"
        outcome = self.wait(case, record,
                            [(runner.FOUND, {"status": {"status_str": "success"}})],
                            [runner.ABSENT])
        self.assertEqual(outcome, "success")
        self.assertFalse(record["cancelRequested"])

    def test_unreadable_cancel_is_not_reported_as_stopped(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["cancelRequested"] = True
        record["segs"][0]["promptId"] = "p1"
        outcome = self.wait(case, record, [(runner.UNKNOWN, None), (runner.UNKNOWN, None)],
                            [runner.UNKNOWN, runner.UNKNOWN])
        self.assertEqual(outcome, "cancel_unconfirmed")

    def test_an_interrupt_we_asked_for_is_not_a_failed_segment(self):
        """ComfyUI files an interrupted prompt as an error. Stopping is not failing."""
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["cancelRequested"] = True
        record["segs"][0]["promptId"] = "p1"
        record["segs"][0]["state"] = runner.SEG_RUNNING
        entry = {"status": {"status_str": "error", "completed": False,
                            "messages": [["execution_interrupted", {"prompt_id": "p1"}]]}}
        outcome = self.wait(case, record, [(runner.FOUND, entry)], [])
        self.assertEqual(outcome, "cancelled")
        self.assertFalse(record["cancelRequested"])
        self.assertEqual(record["segs"][0]["state"], runner.SEG_RUNNING,
                         "the segment was relabelled without keeping the video")

    def test_a_video_written_before_the_interrupt_is_kept(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["cancelRequested"] = True
        record["segs"][0]["promptId"] = "p1"
        entry = {"status": {"status_str": "error", "completed": False,
                            "messages": [["execution_interrupted", {"prompt_id": "p1"}]]},
                 "outputs": {"9": {"gifs": [{"filename": "h3_seq_01.mp4",
                                             "subfolder": "", "type": "output"}]}}}
        outcome = self.wait(case, record, [(runner.FOUND, entry)], [])
        self.assertEqual(outcome, "cancelled")
        self.assertEqual(record["segs"][0]["videoName"], "h3_seq_01.mp4")
        self.assertEqual(record["segs"][0]["state"], runner.SEG_DONE)

    def test_an_entry_that_says_nothing_is_not_a_failure(self):
        case = self.case()
        record = self.record()
        record["state"] = store.RUNNING
        record["segs"][0]["promptId"] = "p1"
        outcome = self.wait(case, record, [(runner.FOUND, {"status": {}})], [])
        self.assertEqual(outcome, "unreadable")

    def test_a_settled_stop_keeps_the_video_that_landed_first(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        entry = {"status": {"status_str": "error",
                            "messages": [["execution_interrupted", {"prompt_id": "p1"}]]},
                 "outputs": {"9": {"gifs": [{"filename": "h3_seq_01.mp4",
                                             "subfolder": "", "type": "output"}]}}}
        with mock.patch.object(runner, "_history", lambda pid: (runner.FOUND, entry)):
            case._settle_stop(record, "stopped by the phone")
        self.assertEqual(record["state"], store.STOPPED)
        self.assertEqual(record["segs"][0]["state"], runner.SEG_DONE)
        self.assertEqual(record["segs"][0]["videoName"], "h3_seq_01.mp4")


class StoreRobustnessTests(Scratch):
    def test_text_schema_version_is_isolated_to_its_file(self):
        store.save(self.record("good", count=1))
        with open(os.path.join(self.folder, "odd.json"), "w", encoding="utf-8") as handle:
            json.dump({"chainId": "odd", "schemaVersion": "abc"}, handle)
        rows = {chain_id: problem for chain_id, _record, problem in store.scan()}
        self.assertEqual(rows["odd"], store.SCHEMA)
        self.assertIsNone(rows["good"], "one bad file took the whole listing down")

    def test_unreadable_folder_is_reported_not_read_as_empty(self):
        with mock.patch.object(runner.config, "CHAINS_PATH",
                               os.path.join(self.folder, "gone")):
            with mock.patch.object(store.config, "CHAINS_PATH",
                                   os.path.join(self.folder, "gone")):
                with self.assertRaises(store.StoreUnavailable):
                    store.scan()
                rows, error = store.scan_safe()
        self.assertEqual(rows, [])
        self.assertTrue(error)

    def test_failed_backup_blocks_the_rewrite(self):
        legacy = {"chainId": "old", "segments": 1, "state": "done", "currentSegment": 1,
                  "segs": [{"index": 1, "state": "done"}], "plan": plan(1)}
        path = os.path.join(self.folder, "old.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(legacy, handle)
        record, _ = store.read("old")
        with mock.patch.object(store, "backup", lambda chain_id: None):
            with self.assertRaises(OSError):
                store.save(record)
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), legacy, "an upgrade overwrote the original")


class NumericGateTests(ApiTests):
    def create(self, params):
        return asyncio.run(self.api.create_chain(self.Request({
            "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
            "plan": [{"prompt": "a", "references": ["a.png"], "params": params}],
            "numbering": {"prefix": "x"}})))

    def test_non_finite_and_overflowing_numbers_are_refused(self):
        open(os.path.join(self.inp, "a.png"), "wb").close()
        for value in (float("nan"), float("inf"), 10 ** 400):
            response = self.create({"width": value})
            self.assertEqual(response.status, 400, value)
            self.assertEqual(self.body(response)["error"], "bad_plan")

    def test_out_of_range_values_are_refused_by_name(self):
        open(os.path.join(self.inp, "a.png"), "wb").close()
        for params in ({"width": 0}, {"height": 99999}, {"steps": 0}, {"fps": 0},
                       {"seconds": -1}):
            response = self.create(params)
            self.assertEqual(response.status, 400, params)
            self.assertIn("must be between", self.body(response)["message"])


class QueueTimeoutPolicyTests(ApiTests):
    """`policy.queueTimeoutSec` is the second clock, so it is checked on its own."""

    def test_zero_means_no_limit(self):
        self.assertIsNone(self.api._policy_problem({"queueTimeoutSec": 0}))
        self.assertIsNone(self.api._policy_problem({"segmentTimeoutSec": 600}))
        self.assertIsNone(self.api._policy_problem({"queueTimeoutSec": 6 * 3600}))

    def test_nonsense_limits_are_refused_by_name(self):
        for value in (-5, 5, True, "later", float("nan"), 10 ** 9):
            problem = self.api._policy_problem({"queueTimeoutSec": value})
            self.assertIsNotNone(problem, value)
            self.assertIn("queueTimeoutSec", problem)

    def test_a_bad_limit_is_refused_before_the_plan_is_read(self):
        response = asyncio.run(self.api.create_chain(self.Request({
            "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
            "plan": [{"prompt": "a"}],
            "policy": {"queueTimeoutSec": -1}})))
        self.assertEqual(response.status, 400)
        self.assertEqual(self.body(response)["error"], "bad_policy")


class SystemRouteTests(ApiTests):
    def test_readings_answer_even_when_nothing_can_be_measured(self):
        response = asyncio.run(self.api.system(self.Request(None)))
        self.assertEqual(response.status, 200)
        body = self.body(response)
        self.assertIn("version", body)
        self.assertIsInstance(body["gpus"], list)

    def test_a_machine_without_psutil_or_nvml_still_answers(self):
        from h3relay import system as system_info
        with mock.patch.dict(sys.modules, {"psutil": None}):
            body = system_info.sample(force=True)
        self.assertIn("gpus", body)
        self.assertIsNone(body.get("ram"))


class TailVersionTests(Scratch):
    def test_a_new_version_never_replaces_the_old_one(self):
        from h3relay import tail as tails
        seg = {"index": 1, "tailVersions": []}
        first_id, first = tails.reserve("c1", seg, "auto")
        os.makedirs(os.path.dirname(first), exist_ok=True)
        with open(first, "wb") as handle:
            handle.write(b"one")
        tails.register("c1", seg, first_id, "auto")
        second_id, second = tails.reserve("c1", seg, "auto")
        with open(second, "wb") as handle:
            handle.write(b"two")
        tails.register("c1", seg, second_id, "auto")
        self.assertEqual([v["id"] for v in seg["tailVersions"]], ["v001", "v002"])
        self.assertTrue(os.path.isfile(first), "the older tail was overwritten")
        self.assertEqual(seg["activeTailVersionId"], "v002")
        self.assertEqual(tails.path_of(seg), "h3_tails/c1/segment_001/v002.png")

    def test_two_segments_do_not_share_a_tail_file(self):
        from h3relay import tail as tails
        one = {"index": 1, "tailVersions": []}
        two = {"index": 2, "tailVersions": []}
        self.assertNotEqual(tails.relative("c1", one, "v001"),
                            tails.relative("c1", two, "v001"))
        one_id, one_path = tails.reserve("c1", one, "auto")
        two_id, two_path = tails.reserve("c1", two, "auto")
        self.assertEqual((one_id, two_id), ("v001", "v001"))
        self.assertNotEqual(one_path, two_path)
        with open(one_path, "wb") as handle:
            handle.write(b"first")
        with open(two_path, "wb") as handle:
            handle.write(b"second")
        with open(one_path, "rb") as handle:
            self.assertEqual(handle.read(), b"first")

    def test_a_number_is_never_reissued(self):
        from h3relay import tail as tails
        seg = {"index": 1, "tailVersions": [{"id": "v001"}, {"id": "v002"}]}
        self.assertEqual(tails.next_id("c1", seg), "v003")
        # A version dropped from the record still owns its number: the file is there.
        only = {"index": 1, "tailVersions": []}
        _vid, path = tails.reserve("c1", only, "auto")
        with open(path, "wb") as handle:
            handle.write(b"x")
        self.assertEqual(tails.next_id("c1", only), "v002")

    def test_an_empty_tail_file_is_not_recorded(self):
        from h3relay import tail as tails
        seg = {"index": 1, "tailVersions": []}
        version_id, path = tails.reserve("c1", seg, "auto")
        with self.assertRaises(OSError):
            tails.register("c1", seg, version_id, "auto")
        self.assertEqual(seg["tailVersions"], [])
        with open(path, "wb") as handle:
            handle.write(b"pixels")
        tails.register("c1", seg, version_id, "auto")
        self.assertEqual(seg["activeTailVersionId"], version_id)

    def test_a_legacy_tail_is_still_readable(self):
        from h3relay import tail as tails
        seg = {"index": 1, "tail": {"path": "/tmp/h3_tail_c1_01.png"}}
        self.assertEqual(tails.path_of(seg), "/tmp/h3_tail_c1_01.png")
        # And the new one sits beside it rather than on top of it.
        self.assertEqual(tails.relative("c1", seg, "v001"), "h3_tails/c1/segment_001/v001.png")


class RetryTests(Scratch):
    def test_retry_resets_from_that_segment_and_keeps_the_files(self):
        case = self.case()
        record = store.save(self.record(count=3))
        case.records[record["chainId"]] = record
        video = os.path.join(self.out, "one.mp4")
        with open(video, "wb") as handle:
            handle.write(b"v")
        record["state"] = store.FAILED
        record["segments"] = 3
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "one.mp4",
                                  "videoName": "one.mp4", "videoType": "output"})
        record["segs"][1].update({"state": runner.SEG_FAILED, "note": "boom"})
        record["segs"][2].update({"state": runner.SEG_PENDING})
        with mock.patch.object(case, "ensure_started", lambda: None):
            outcome = case.retry_segment(record["chainId"], 2)
        self.assertTrue(outcome["ok"])
        self.assertEqual(record["currentSegment"], 2)
        self.assertEqual(record["segs"][0]["state"], runner.SEG_DONE)
        self.assertEqual(record["segs"][1]["state"], runner.SEG_PENDING)
        self.assertTrue(record["segs"][1]["stale"])
        self.assertEqual(record["segs"][1]["attempts"][-1]["kind"], "manual_retry")
        self.assertTrue(os.path.isfile(video), "retrying deleted an already produced video")

    def test_retry_is_refused_while_running(self):
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        self.assertEqual(case.retry_segment(record["chainId"], 1)["reason"], "still_running")


class RetrySeedTests(Scratch):
    """A re-run has to render something else, or it was GPU time for nothing."""

    def finished(self, count=3):
        case = self.case()
        record = store.save(self.record(count=count))
        case.records[record["chainId"]] = record
        for seg in record["segs"]:
            seg["state"] = runner.SEG_DONE
            seg["video"] = "v%d.mp4" % seg["index"]
        record["state"] = store.DONE
        return case, record

    def retry(self, case, record, index, mode="target_only"):
        with mock.patch.object(case, "ensure_started", lambda: None):
            return case.retry_segment(record["chainId"], index, mode)

    def test_the_target_gets_a_seed_it_has_not_used(self):
        case, record = self.finished()
        before = record["plan"][1]["seed"]
        outcome = self.retry(case, record, 2)
        self.assertTrue(outcome["ok"])
        after = record["plan"][1]["seed"]
        self.assertNotEqual(after, before)
        # And never the one the segment before it renders with.
        self.assertNotEqual(after, record["plan"][0]["seed"])
        attempt = record["segs"][1]["attempts"][-1]
        self.assertEqual((attempt["seedFrom"], attempt["seedTo"]), (before, after))
        self.assertEqual(record["segs"][1]["seed"], after)

    def test_only_the_touched_segments_are_rolled(self):
        case, record = self.finished()
        untouched = record["plan"][0]["seed"]
        outcome = self.retry(case, record, 2, "target_and_following")
        self.assertTrue(outcome["ok"])
        self.assertEqual(record["plan"][0]["seed"], untouched)
        self.assertNotEqual(record["plan"][1]["seed"], 2)
        self.assertNotEqual(record["plan"][2]["seed"], 3)

    def test_a_seed_inside_the_graph_is_rewritten_too(self):
        # The phone paints the whole graph, so this — not the plan's own seed — is where
        # the value that reaches the sampler actually lives.
        case = self.case()
        record = store.save(self.record(count=2))
        case.records[record["chainId"]] = record
        record["plan"][0] = {"prompt": "p1", "params": {}, "references": [],
                             "graph": {"9": {"inputs": {"seed": 111}},
                                       "12": {"inputs": {"noise_seed": 222}}}}
        record["plan"][1] = {"prompt": "p2", "params": {}, "references": [],
                             "graph": {"9": {"inputs": {"seed": 333}}}}
        record["state"] = store.FAILED
        record["segs"][1]["state"] = runner.SEG_FAILED
        outcome = self.retry(case, record, 2)
        self.assertTrue(outcome["ok"])
        rolled = record["plan"][1]["graph"]["9"]["inputs"]["seed"]
        self.assertNotEqual(rolled, 333)
        self.assertNotEqual(rolled, 111, "it re-used the previous segment's seed")
        self.assertEqual(record["segs"][1]["seed"], rolled)

    def test_a_wired_seed_is_left_alone(self):
        # ["7", 0] is a wire to another node's output, not a value. Rewriting it would
        # break the graph the user painted.
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["plan"] = [{"prompt": "p1", "params": {}, "references": [],
                           "graph": {"9": {"inputs": {"seed": ["7", 0], "steps": 20}}}}]
        record["state"] = store.FAILED
        record["segs"][0]["state"] = runner.SEG_FAILED
        outcome = self.retry(case, record, 1)
        self.assertTrue(outcome["ok"])
        self.assertEqual(record["plan"][0]["graph"]["9"]["inputs"]["seed"], ["7", 0])
        self.assertIsNone(record["segs"][0]["attempts"][-1]["seedTo"])
        self.assertNotIn("seed", record["segs"][0])

    def test_a_plan_seed_does_not_stand_in_for_a_wired_graph(self):
        # The graph runs, the plan's own seed field does not. With every seed in the graph
        # wired to another node there is no literal to rewrite, so a new number written down
        # here would be a promise the picture does not keep: the row would show a seed that
        # never reached the sampler.
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["plan"] = [{"prompt": "p1", "params": {}, "references": [], "seed": 777,
                           "graph": {"9": {"inputs": {"seed": ["7", 0], "steps": 20}}}}]
        record["state"] = store.FAILED
        record["segs"][0]["state"] = runner.SEG_FAILED
        outcome = self.retry(case, record, 1)
        self.assertTrue(outcome["ok"])
        self.assertEqual(record["plan"][0]["seed"], 777)
        self.assertEqual(record["plan"][0]["graph"]["9"]["inputs"]["seed"], ["7", 0])
        self.assertNotIn("seed", record["segs"][0])
        attempt = record["segs"][0]["attempts"][-1]
        self.assertEqual((attempt["seedFrom"], attempt["seedTo"]), (None, None))
        self.assertEqual(runner.effective_seed(record, 1), 777)

    def test_a_rolled_seed_is_what_the_row_reports(self):
        case, record = self.finished(count=2)
        self.retry(case, record, 2)
        self.assertEqual(runner.effective_seed(record, 2), record["plan"][1]["seed"])
        # Before any re-run the plan is the only thing naming one.
        self.assertEqual(runner.effective_seed(record, 1), record["plan"][0]["seed"])
        self.assertIsNone(runner.effective_seed(record, 9))


class DetailSeedRouteTests(ApiTests):
    def test_the_rows_carry_the_seed_without_editing_the_record(self):
        record = store.save(self.record("c9", count=2))
        record["plan"] = [dict(step, seed=500 + step["seed"]) for step in record["plan"]]
        runner.RUNNER.records["c9"] = record
        response = asyncio.run(self.api.chain_status(
            self.Request(None, match={"chain_id": "c9"})))
        rows = self.body(response)["segments"]
        self.assertEqual([row["seed"] for row in rows], [501, 502])
        # Reading a chain must never write its "_segments" back.
        self.assertEqual([seg.get("seed") for seg in record["segs"]], [None, None])


class HistoryTests(Scratch):
    def test_filters_and_archived_handling(self):
        from h3relay import history
        done = self.record("a", count=1)
        done["state"] = store.DONE
        done["segs"][0]["state"] = runner.SEG_DONE
        broken = self.record("b", count=1)
        broken["state"] = store.FAILED
        broken["needsReview"] = True
        page, total = history.query([done, broken], status="finished")
        self.assertEqual([item["chainId"] for item in page], ["a"])
        page, total = history.query([done, broken], status="active")
        self.assertEqual(page, [])
        self.assertTrue(history.protected(broken))
        self.assertIsNone(history.protected(done))

    def test_archive_is_refused_for_a_record_awaiting_review(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["needsReview"] = True
        self.assertEqual(case.archive(record["chainId"])["reason"], "protected")


class SchedulerTests(Scratch):
    def test_priority_orders_the_queue_without_touching_a_running_chain(self):
        from h3relay import scheduler
        low = self.record("low", count=1)
        low["state"] = store.QUEUED
        high = self.record("high", count=1)
        high["state"] = store.QUEUED
        scheduler.set_priority(high, 50)
        self.assertEqual([item["chainId"] for item in scheduler.order([low, high])],
                         ["high", "low"])
        running = self.record("running", count=1)
        running["state"] = store.RUNNING
        with self.assertRaises(ValueError):
            scheduler.set_priority(running, 1)

    def test_priority_is_bounded(self):
        from h3relay import scheduler
        record = self.record("c1", count=1)
        record["state"] = store.QUEUED
        with self.assertRaises(ValueError):
            scheduler.set_priority(record, scheduler.MAX_PRIORITY + 1)


class ProjectTests(Scratch):
    def test_export_and_import_round_trip(self):
        from h3relay import projects
        open(os.path.join(self.inp, "a.png"), "wb").close()
        record = self.record(count=2)
        record["plan"][0]["graph"] = {"1": {"class_type": "SaveVideo",
                                           "inputs": {"filename_prefix": "x"}}}
        payload = projects.export(record, include_graphs=True)
        loaded, issues = projects.load(payload)
        self.assertEqual(issues, [])
        self.assertEqual(len(loaded["project"]["plan"]), 2)
        self.assertIn("1", loaded["project"]["plan"][0]["graph"])

    def test_a_package_that_escapes_the_folder_is_refused(self):
        import io
        import zipfile
        from h3relay import projects
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("../evil.json", "{}")
        with self.assertRaises(ValueError):
            projects.load(buffer.getvalue())


class DiagnosticsTests(Scratch):
    def test_bundle_lists_every_file_with_a_hash(self):
        import io
        import zipfile
        from h3relay import diagnostics
        record = self.record(count=1)
        payload = diagnostics.build(record, include_prompts=False, include_graph=False)
        with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
            names = set(bundle.namelist())
            manifest = json.loads(bundle.read("manifest.json"))
        self.assertTrue({"chain.json", "events.jsonl", "environment.json",
                         "results.json", "manifest.json"} <= names)
        for row in manifest["files"]:
            self.assertEqual(len(row["sha256"]), 64)
        self.assertNotIn("p1", json.loads(zipfile.ZipFile(io.BytesIO(payload)).read("chain.json")).get("prompts", ""))


class StreamTests(Scratch):
    def test_events_are_numbered_and_readable(self):
        from h3relay import events
        with mock.patch.object(events, "folder", lambda: self.folder):
            events.log("c1", "segment_submitted", segment=1)
            events.log("c1", "segment_video", segment=1, bytes=10)
            rows = events.read("c1")
        self.assertEqual([row["event"] for row in rows], ["segment_submitted", "segment_video"])
        self.assertLess(rows[0]["seq"], rows[1]["seq"])


    def test_an_empty_buffer_after_a_restart_asks_the_client_to_re_poll(self):
        """Numbers were issued by the previous process; this one holds none of the rows.

        Answering "complete" here is what makes a reconnecting phone show a chain that
        stopped changing hours ago and never correct itself.
        """
        from h3relay import stream
        with mock.patch.object(stream, "_recent", stream.deque(maxlen=stream.RECENT)), \
                mock.patch.object(stream, "_last_seq", 0), \
                mock.patch.object(stream.events, "current_seq", lambda: 40):
            rows, complete = stream._missed(12)
        self.assertEqual(rows, [])
        self.assertFalse(complete)
        with mock.patch.object(stream, "_recent", stream.deque(maxlen=stream.RECENT)), \
                mock.patch.object(stream, "_last_seq", 0), \
                mock.patch.object(stream.events, "current_seq", lambda: 40):
            # A client that already saw the newest number is up to date, not behind.
            rows, complete = stream._missed(40)
        self.assertEqual(rows, [])
        self.assertTrue(complete)

    def test_last_seq_does_not_restart_at_zero(self):
        from h3relay import stream
        with mock.patch.object(stream, "_last_seq", 0), \
                mock.patch.object(stream.events, "current_seq", lambda: 77):
            self.assertEqual(stream.last_seq(), 77)


class CapabilityTests(ApiTests):
    def test_info_lists_capabilities_and_schema(self):
        from h3relay import VERSION
        payload = self.api._info()
        self.assertEqual(payload["version"], VERSION)
        for name in ("segmentRetry", "tailReextract", "manualTail", "integrityCheck",
                     "projectImportExport", "queuePriority", "eventStream",
                     "transitionModes", "seriesFolders"):
            self.assertIn(name, payload["capabilities"])
        self.assertEqual(payload["schemaVersion"], store.SCHEMA_VERSION)


class HistoryRouteTests(Scratch):
    """The route must hand the filter the same words the filter expects.

    Boolean versus "hide"/"only"/"all" is the kind of mismatch that returns an empty
    list with a 200, which looks exactly like "no history yet".
    """

    Request = ApiTests.Request
    body = ApiTests.body

    def setUp(self):
        super().setUp()
        from h3relay import api
        self.api = api
        self.patches.append(mock.patch.object(api.config, "enabled", lambda: True))
        for patch in self.patches[len(self.patches) - 1:]:
            patch.start()

    def run_list(self, query):
        done = store.save(self.record("c1", count=1))
        done["state"] = store.DONE
        patches = [mock.patch.object(self.api.runner.RUNNER, "records", {"c1": done}),
                   mock.patch.object(self.api.runner.RUNNER, "_loaded", True)]
        for patch in patches:
            patch.start()
        try:
            response = asyncio.run(self.api.history_list(self.Request(None, query=query)))
        finally:
            for patch in patches:
                patch.stop()
        self.assertEqual(response.status, 200)
        return self.body(response)

    def test_ordinary_history_is_not_empty(self):
        payload = self.run_list({})
        self.assertEqual(payload["total"], 1)
        self.assertEqual(payload["chains"][0]["chainId"], "c1")

    def test_archived_is_hidden_by_default_and_listed_when_asked(self):
        self.assertEqual(self.run_list({"archived": "only"})["total"], 0)
        self.assertEqual(self.run_list({"archived": "all"})["total"], 1)


class CleanupTests(ApiTests):
    def test_protected_records_are_refused_by_the_backend(self):
        done = store.save(self.record("done", count=1))
        broken = store.save(self.record("broken", count=1))
        done["state"] = store.DONE
        broken["state"] = store.FAILED
        broken["needsReview"] = True
        patches = [mock.patch.object(self.api.runner.RUNNER, "records",
                                     {"done": done, "broken": broken}),
                   mock.patch.object(self.api.runner.RUNNER, "_loaded", True)]
        for patch in patches:
            patch.start()
        try:
            response = asyncio.run(self.api.chain_cleanup(
                self.Request({"chainIds": ["done", "broken"]})))
        finally:
            for patch in patches:
                patch.stop()
        payload = self.body(response)
        self.assertEqual(payload["removed"], ["done"])
        self.assertEqual(payload["refused"][0]["chainId"], "broken")
        self.assertEqual(payload["refused"][0]["reason"], "protected")
        self.assertTrue(os.path.exists(os.path.join(self.folder, "broken.json")))


class RetryModeTests(Scratch):
    """Re-running one segment must not silently re-run the whole tail of a chain."""

    def prepared(self, count=3, done_all=True):
        case = self.case()
        record = store.save(self.record(count=count))
        case.records[record["chainId"]] = record
        record["segments"] = count
        for position, seg in enumerate(record["segs"]):
            seg["state"] = runner.SEG_DONE if done_all else runner.SEG_PENDING
            seg["video"] = "v%d.mp4" % (position + 1)
        record["state"] = store.DONE
        return case, record

    def test_one_finished_segment_after_the_target_needs_a_mode(self):
        case, record = self.prepared()
        with mock.patch.object(case, "ensure_started", lambda: None):
            outcome = case.retry_segment(record["chainId"], 2)
        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["reason"], "mode_required")
        self.assertEqual(outcome["following"], [3])
        # Nothing was touched: a refused retry must not have reset a single row.
        self.assertEqual([seg["state"] for seg in record["segs"]],
                         [runner.SEG_DONE] * 3)

    def test_target_only_keeps_the_finished_segment_but_marks_it_stale(self):
        case, record = self.prepared()
        with mock.patch.object(case, "ensure_started", lambda: None):
            outcome = case.retry_segment(record["chainId"], 2, "target_only")
        self.assertTrue(outcome["ok"])
        self.assertEqual(record["segs"][1]["state"], runner.SEG_PENDING)
        self.assertEqual(record["segs"][2]["state"], runner.SEG_DONE)
        self.assertTrue(record["segs"][2]["stale"])

    def test_target_and_following_resets_everything_after_it(self):
        case, record = self.prepared()
        with mock.patch.object(case, "ensure_started", lambda: None):
            outcome = case.retry_segment(record["chainId"], 2, "target_and_following")
        self.assertTrue(outcome["ok"])
        self.assertEqual([seg["state"] for seg in record["segs"]],
                         [runner.SEG_DONE, runner.SEG_PENDING, runner.SEG_PENDING])

    def test_an_archived_chain_is_refused(self):
        case, record = self.prepared()
        record["archived"] = True
        outcome = case.retry_segment(record["chainId"], 2, "target_only")
        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["reason"], "archived")

    def test_a_protected_chain_is_refused(self):
        case, record = self.prepared()
        record["needsReview"] = True
        outcome = case.retry_segment(record["chainId"], 1, "target_only")
        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["reason"], "protected")


class CancelAfterFinishTests(Scratch):
    """A hard stop that arrives after the prompt finished must keep its video."""

    def test_a_finished_prompt_is_not_relabelled_stopped(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        with mock.patch.object(runner, "_history",
                               lambda pid: (runner.FOUND, {"status": {"status_str": "success"}})):
            outcome = case.stop(record["chainId"], True)
        # Still running with the stop recorded: the loop collects the video first.
        self.assertEqual(outcome["state"], store.RUNNING)
        self.assertTrue(outcome["stopRequested"])
        self.assertFalse(outcome["cancelRequested"])
        self.assertEqual(record["segs"][0]["state"], runner.SEG_RUNNING)

    def test_the_loop_adopts_the_video_and_then_stops(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["cancelRequested"] = True
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        adopted = []
        with mock.patch.object(runner, "_history",
                               lambda pid: (runner.FOUND, {"status": {"status_str": "success"}})), \
                mock.patch.object(case, "_adopt_video",
                                  lambda rec, seg, entry: adopted.append(seg["index"]) or True):
            case._reconcile_cancels()
        self.assertEqual(adopted, [1])
        self.assertEqual(record["state"], store.STOPPED)
        # The video came first, so the segment that produced it is a result, not a
        # casualty of the stop.
        self.assertEqual(record["segs"][0]["state"], runner.SEG_DONE)


class RestartExtractTests(Scratch):
    def test_a_restart_that_finds_the_video_recovers_the_tail(self):
        case = self.case()
        record = store.save(self.record(count=2))
        case.records[record["chainId"]] = record
        seg = record["segs"][0]
        seg.update({"state": runner.SEG_EXTRACTING, "promptId": "p-old",
                    "video": "one.mp4", "videoType": "output", "videoName": "one.mp4"})
        with open(os.path.join(self.out, "one.mp4"), "wb") as handle:
            handle.write(b"v")
        record["state"] = store.RUNNING
        store.save(record)
        case._loaded = False
        with mock.patch.object(case, "ensure_started", lambda: None):
            case.resume_all()
        loaded = case.get(record["chainId"])
        self.assertTrue(loaded["segs"][0].get("restartHaveVideo"))
        self.assertEqual(case._resolve_restart(loaded, loaded["segs"][0]), "extract")


class AdoptFromDiskTests(Scratch):
    """A video that landed without its record used to be rendered a second time."""

    def test_the_file_the_chain_named_is_adopted(self):
        case = self.case()
        record = store.save(self.record(count=2))
        case.records[record["chainId"]] = record
        seg = record["segs"][0]
        seg.update({"state": runner.SEG_QUEUED, "attemptId": "a001"})
        prefix = graph.segment_prefix(record.get("numbering") or {}, 1, "a001")
        name = prefix + "0001.mp4"
        with open(os.path.join(self.out, name), "wb") as handle:
            handle.write(b"v")
        self.assertTrue(case._adopt_from_disk(record, seg))
        self.assertEqual(seg["videoName"], name)
        self.assertEqual(seg["videoSubfolder"], "")
        self.assertEqual(seg["videoType"], "output")
        self.assertTrue(seg["restartHaveVideo"])
        self.assertEqual(case._resolve_restart(record, seg), "extract")

    def test_two_files_under_one_prefix_are_not_chosen_between(self):
        case = self.case()
        record = store.save(self.record(count=2))
        case.records[record["chainId"]] = record
        seg = record["segs"][0]
        seg.update({"state": runner.SEG_QUEUED, "attemptId": "a001"})
        prefix = graph.segment_prefix(record.get("numbering") or {}, 1, "a001")
        for name in (prefix + "0001.mp4", prefix + "0001_.mp4"):
            with open(os.path.join(self.out, name), "wb") as handle:
                handle.write(b"v")
        self.assertFalse(case._adopt_from_disk(record, seg))
        self.assertFalse(seg.get("video"))

    def test_an_empty_file_is_not_a_result(self):
        case = self.case()
        record = store.save(self.record(count=2))
        case.records[record["chainId"]] = record
        seg = record["segs"][0]
        seg.update({"state": runner.SEG_QUEUED, "attemptId": "a001"})
        prefix = graph.segment_prefix(record.get("numbering") or {}, 1, "a001")
        with open(os.path.join(self.out, prefix + "0001.mp4"), "wb"):
            pass
        self.assertFalse(case._adopt_from_disk(record, seg))


class IntegrityGateTests(Scratch):
    def test_an_unreadable_video_does_not_become_a_finished_segment(self):
        """Marking it done hands the next segment a tail cut from a broken file."""
        from h3relay import frame
        case = self.case()
        record = store.save(self.record(count=2))
        case.records[record["chainId"]] = record
        seg = record["segs"][0]
        seg.update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        with open(os.path.join(self.out, "one.mp4"), "wb") as handle:
            handle.write(b"v")
        entry = {"status": {"status_str": "success"},
                 "outputs": {"9": {"gifs": [{"filename": "one.mp4", "subfolder": "",
                                             "type": "output"}]}}}
        with mock.patch.object(runner, "_history", lambda pid: (runner.FOUND, entry)), \
                mock.patch.object(runner.integrity, "check",
                                  lambda path, kind: {"status": "invalid", "reason": "no moov"}):
            with self.assertRaises(frame.FrameError):
                asyncio.run(case._finish_segment(record, seg, 1))
        self.assertNotEqual(seg["state"], runner.SEG_DONE)


class PriorityTests(Scratch):
    def test_priority_is_refused_once_the_chain_has_started(self):
        from h3relay import scheduler
        record = self.record(count=2)
        record["state"] = store.QUEUED
        record["segs"][0]["attempts"] = [{"kind": "manual_retry"}]
        with self.assertRaises(ValueError):
            scheduler.set_priority(record, 2)


class VerifyPersistenceTests(Scratch):
    def test_a_check_that_cannot_be_written_is_not_reported_as_done(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "one.mp4",
                                  "videoName": "one.mp4", "videoType": "output"})
        with open(os.path.join(self.out, "one.mp4"), "wb") as handle:
            handle.write(b"v")
        with mock.patch.object(store, "save", side_effect=OSError("read-only")):
            with self.assertRaises(runner.StorageUnavailable):
                case.verify_segment(record["chainId"], 1)


class ProjectShapeTests(Scratch):
    def test_branch_refuses_the_last_segment(self):
        from h3relay import projects
        record = store.save(self.record(count=2))
        for seg in record["segs"]:
            seg["state"] = runner.SEG_DONE
        with self.assertRaises(ValueError):
            projects.branch(record, 2, "b1")

    def test_branch_refuses_a_stale_segment(self):
        from h3relay import projects
        record = store.save(self.record(count=3))
        for seg in record["segs"]:
            seg["state"] = runner.SEG_DONE
        record["segs"][0]["tail"] = {"path": "h3_tails/c1/segment_001/v001.png"}
        record["segs"][0]["stale"] = True
        with self.assertRaises(ValueError):
            projects.branch(record, 1, "b1")

    def test_copy_starts_from_a_clean_record(self):
        from h3relay import projects
        record = store.save(self.record(count=2))
        record["segs"][0].update({"state": runner.SEG_DONE, "promptId": "p1",
                                  "video": "one.mp4", "tailVersions": [{"id": "v001"}]})
        clone = projects.copy(record, "copy1")
        self.assertEqual(clone["chainId"], "copy1")
        self.assertEqual(clone["state"], "draft")
        for seg in clone["segs"]:
            self.assertEqual(seg["state"], "pending")
            self.assertIsNone(seg["promptId"])
            self.assertIsNone(seg["video"])
            self.assertEqual(seg["tailVersions"], [])

    def test_a_small_package_that_expands_too_far_is_refused(self):
        import io
        import zipfile
        from h3relay import projects
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("project.json", "{}")
            bundle.writestr("graphs/01.json", b"\0" * (1024 * 1024 + 1))
        with self.assertRaises(ValueError):
            projects.load(buffer.getvalue())


class DraftEditTests(ApiTests):
    def draft(self, template="itv_h3_mobile_r2v"):
        from h3relay import projects
        self.patches.append(mock.patch.object(projects, "drafts_dir", lambda: self.folder))
        self.patches[-1].start()
        record = projects.as_draft({"project": {"templateId": template,
                                                "plan": [{"prompt": "a", "references": []}]}},
                                   "draft-abc")
        projects.save_draft(record)
        return projects

    def test_a_draft_field_outside_the_editable_set_is_refused(self):
        self.draft()
        response = asyncio.run(self.api.draft_update(
            self.Request({"state": "running"}, match={"draft_id": "draft-abc"})))
        self.assertEqual(response.status, 400)
        self.assertEqual(self.body(response)["error"], "bad_field")

    def test_a_draft_can_be_edited_and_read_back(self):
        projects = self.draft()
        response = asyncio.run(self.api.draft_update(
            self.Request({"title": "第二版",
                          "plan": [{"prompt": "b", "references": []}]},
                         match={"draft_id": "draft-abc"})))
        self.assertEqual(response.status, 200, response.text)
        stored = projects.get_draft("draft-abc")
        self.assertEqual(stored["title"], "第二版")
        self.assertEqual(stored["plan"][0]["prompt"], "b")

    def test_a_draft_that_names_an_unknown_workflow_is_refused(self):
        self.draft(template="no_such_template")
        response = asyncio.run(self.api.draft_submit(
            self.Request({}, match={"draft_id": "draft-abc"})))
        # Submitting must refuse instead of queueing a chain this server cannot run.
        self.assertEqual(response.status, 409)
        self.assertEqual(self.body(response)["error"], "template_unknown")


class ArtifactOwnershipTests(Scratch):
    """Which file a record names, and whether deleting the record may take it.

    The audit forced this one by hand: a record marked `temp` whose name also existed in
    output was deleted, and the output file disappeared while the temp file stayed. The
    save, the read and the delete each built their own path, and only the delete built it
    from output/ alone.
    """

    def wire(self, record, index=1, **fields):
        record["segs"][index - 1].update({"state": runner.SEG_DONE, **fields})
        return record["segs"][index - 1]

    def write(self, *parts):
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"v")
        return path

    def test_a_temp_result_is_removed_from_temp_and_leaves_output_alone(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        temp = os.path.join(os.path.dirname(self.out), "temp")
        real = self.write(temp, "clip.mp4")
        decoy = self.write(self.out, "clip.mp4")
        self.wire(record, video="clip.mp4", videoName="clip.mp4", videoSubfolder="",
                  videoType="temp")

        outcome = case.forget(record["chainId"], True)

        self.assertTrue(outcome["removed"])
        self.assertEqual(outcome["files"], ["clip.mp4"])
        self.assertFalse(os.path.exists(real), "the temp video was not removed")
        self.assertTrue(os.path.exists(decoy), "an output file with the same name was deleted")

    def test_a_record_that_names_no_type_keeps_its_file_and_says_why(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        # What a 1.2.0 record holds: a name relative to output/, and no type.
        shell = self.write(self.out, "film.mp4")
        self.wire(record, video="film.mp4")

        outcome = case.forget(record["chainId"], True)

        self.assertTrue(outcome["removed"], "the record itself should still be deletable")
        self.assertEqual(outcome["files"], [])
        self.assertEqual(outcome["skipped"], [{"file": "film.mp4", "reason": "type_not_recorded"}])
        self.assertTrue(os.path.exists(shell), "a file of unknown ownership was removed")

    def test_a_file_another_chain_still_names_is_kept(self):
        case = self.case()
        record = store.save(self.record("c1", count=1))
        copy = store.save(self.record("c2", count=1))
        case.records["c1"] = record
        case.records["c2"] = copy
        for item in (record, copy):
            item["state"] = store.DONE
            self.wire(item, video="film.mp4", videoName="film.mp4", videoSubfolder="",
                      videoType="output")
        shared = self.write(self.out, "film.mp4")

        outcome = case.forget("c1", True)

        self.assertTrue(outcome["removed"])
        self.assertEqual(outcome["files"], [])
        self.assertEqual(outcome["skipped"][0]["reason"], "shared")
        self.assertEqual(outcome["skipped"][0]["chainId"], "c2")
        self.assertTrue(os.path.exists(shared), "a video another chain points at was removed")

    def test_a_missing_file_is_reported_not_ignored(self):
        case = self.case()
        record = store.save(self.record(count=1))
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        self.wire(record, video="gone.mp4", videoName="gone.mp4", videoSubfolder="",
                  videoType="output")

        outcome = case.forget(record["chainId"], True)

        self.assertEqual(outcome["files"], [])
        self.assertEqual(outcome["skipped"], [{"file": "gone.mp4", "reason": "missing"}])


class LegacyPlanMigrationTests(ApiTests):
    """A 1.2.0 record answers two questions, and only one of them used to be asked."""

    def legacy(self, prompt="p1"):
        open(os.path.join(self.inp, "a.png"), "wb").close()
        stored = self.record("c1", count=1)
        stored["plan"] = [{"prompt": prompt, "params": {}, "references": ["a.png"],
                           "seed": 1, "startImage": None, "graph": None}]
        stored["planHash"] = self.api._legacy_digest(stored["plan"])
        stored["planHashVersion"] = 1
        store.save(stored)
        self.patches.append(mock.patch.object(self.api.runner.RUNNER, "records",
                                              {"c1": stored}))
        self.patches.append(mock.patch.object(self.api.runner.RUNNER, "_loaded", True))
        self.patches[-2].start()
        self.patches[-1].start()
        return stored

    def submit(self, plan_body):
        return asyncio.run(self.api.create_chain(self.Request({
            "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
            "plan": plan_body, "numbering": {"prefix": "pp"}})))

    def test_the_same_plan_on_the_same_id_is_still_a_duplicate(self):
        stored = self.legacy()
        response = self.submit([{"prompt": "p1", "references": ["a.png"], "seed": 1}])
        self.assertEqual(response.status, 200, response.text)
        self.assertTrue(self.body(response)["duplicate"])
        self.assertEqual(stored["planHashVersion"], self.api.PLAN_DIGEST_VERSION)

    def test_a_rewritten_prompt_on_the_same_id_is_not_a_duplicate(self):
        # The audit's forced case: same chain id, prompt changed, and the old branch
        # answered 200 duplicate while the stored chain still held the first prompt.
        stored = self.legacy("p1")
        response = self.submit([{"prompt": "revised", "references": ["a.png"], "seed": 1}])
        self.assertEqual(response.status, 409, response.text)
        payload = self.body(response)
        self.assertEqual(payload["error"], "duplicate_mismatch")
        self.assertIn("prompt", payload["detail"])
        self.assertEqual(stored["planHashVersion"], 1, "a refused plan must not be upgraded")

    def test_a_different_seed_is_not_a_duplicate(self):
        self.legacy("p1")
        response = self.submit([{"prompt": "p1", "references": ["a.png"], "seed": 7}])
        self.assertEqual(response.status, 409, response.text)
        self.assertIn("seed", self.body(response)["detail"])

    def test_a_callers_own_graph_cannot_be_proved_identical(self):
        # 1.2.0 never recorded a graph, so a request that carries one cannot be compared.
        # Checked on the comparison itself: a real graph would be refused by the graph
        # precheck first, which is a different answer to a different question.
        recorded = [{"prompt": "p1", "params": {}, "references": ["a.png"], "seed": 1,
                     "startImage": None, "graph": None}]
        incoming = [{"prompt": "p1", "params": {}, "references": ["a.png"], "seed": 1,
                     "startImage": None, "graph": {"1": {"class_type": "LoadImage"}}}]
        detail = self.api._legacy_plan_differs(recorded, incoming)
        self.assertIn("rendered by this caller", detail)

    def test_a_digest_that_does_not_match_its_own_plan_is_not_trusted(self):
        stored = self.legacy("p1")
        stored["planHash"] = "0" * 64
        response = self.submit([{"prompt": "p1", "references": ["a.png"], "seed": 1}])
        self.assertEqual(response.status, 409, response.text)
        self.assertIn("its own plan", self.body(response)["detail"])

    def test_an_upgrade_that_cannot_be_written_is_not_claimed(self):
        stored = self.legacy("p1")
        with mock.patch.object(store, "save", side_effect=OSError("read-only")):
            response = self.submit([{"prompt": "p1", "references": ["a.png"], "seed": 1}])
        self.assertEqual(response.status, 200, response.text)
        self.assertTrue(self.body(response)["legacyHash"],
                        "the answer claimed an upgrade the disk never took")
        self.assertEqual(stored["planHashVersion"], 1)


class WriteBoundaryTests(Scratch):
    """Work that takes seconds must not write the record it started from."""

    def video(self, name="film.mp4"):
        path = os.path.join(self.out, name)
        with open(path, "wb") as handle:
            handle.write(b"v")
        return path

    def done(self, record, **fields):
        record["state"] = store.DONE
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "film.mp4",
                                  "videoName": "film.mp4", "videoSubfolder": "",
                                  "videoType": "output", **fields})
        return record

    def test_a_check_that_ends_after_the_delete_does_not_recreate_the_record(self):
        case = self.case()
        record = self.done(store.save(self.record(count=1)))
        case.records[record["chainId"]] = record
        self.video()

        planned = case.plan_verify(record["chainId"], 1, "video")
        self.assertTrue(planned["ok"], planned)
        case.forget(record["chainId"], True)

        result = runner.integrity.check(planned["path"], "video")
        outcome = case.commit_verify(record["chainId"], 1, "video", result)

        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["reason"], "chain_deleted")
        self.assertFalse(os.path.exists(os.path.join(self.folder, "c1.json")),
                         "the deleted chain came back from a late write")

    def test_a_tail_copy_that_ends_after_the_delete_is_dropped(self):
        case = self.case()
        record = self.done(store.save(self.record(count=2)))
        case.records[record["chainId"]] = record
        os.makedirs(os.path.join(self.inp, "pics"), exist_ok=True)
        with open(os.path.join(self.inp, "pics", "tail.png"), "wb") as handle:
            # A one-pixel PNG the checker can actually read back.
            handle.write(_PNG)
        self.video()

        prepared = case.plan_manual_tail(record["chainId"], 1, "pics/tail.png")
        self.assertTrue(prepared["ok"], prepared)
        case.forget(record["chainId"], True)

        outcome = case.commit_manual_tail(record["chainId"], 1, prepared)

        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["reason"], "chain_deleted")
        self.assertFalse(os.path.exists(os.path.join(self.folder, "c1.json")))

    def test_a_tail_picked_meanwhile_is_not_overwritten(self):
        case = self.case()
        record = self.done(store.save(self.record(count=2)))
        case.records[record["chainId"]] = record
        with open(os.path.join(self.inp, "a.png"), "wb") as handle:
            handle.write(_PNG)
        with open(os.path.join(self.inp, "b.png"), "wb") as handle:
            handle.write(_PNG)
        self.video()

        prepared = case.plan_manual_tail(record["chainId"], 1, "a.png")
        self.assertTrue(prepared["ok"], prepared)
        case.set_manual_tail(record["chainId"], 1, "b.png")
        newer = record["segs"][0]["activeTailVersionId"]

        outcome = case.commit_manual_tail(record["chainId"], 1, prepared)

        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["reason"], "tail_changed")
        self.assertEqual(record["segs"][0]["activeTailVersionId"], newer,
                         "the older picture overwrote the newer choice")

    def test_two_writers_of_one_chain_do_not_share_a_temporary_file(self):
        record = self.record(count=1)
        seen = []
        real = store.os.replace
        with mock.patch.object(store.os, "replace",
                               lambda source, target: (seen.append(source), real(source, target))):
            store.save(record)
            store.save(record)
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen[0], seen[1], "both writes used one temporary name")
        self.assertFalse(any(os.path.exists(name) for name in seen),
                         "a temporary file was left behind")


class ProbeIsolationTests(Scratch):
    """Two extractions must not measure each other's sample frame."""

    def test_each_extraction_gets_its_own_probe_file(self):
        from h3relay import frame
        self.assertNotEqual(frame._scratch(), frame._scratch())

    def test_the_probe_file_is_removed_when_the_extraction_ends(self):
        from h3relay import frame
        video = os.path.join(self.out, "v.mp4")
        with open(video, "wb") as handle:
            handle.write(b"v")
        written = []

        def grab(source, position, target, extra=()):
            written.append(target)
            with open(target, "wb") as handle:
                handle.write(b"x")
            return True

        with mock.patch.object(frame, "duration_seconds", lambda path: 10.0), \
                mock.patch.object(frame, "_grab", grab), \
                mock.patch.object(frame, "_average_brightness", lambda path: 40.0), \
                mock.patch.object(runner.config, "BASE_DIR", self.folder):
            frame.extract_tail(video, os.path.join(self.out, "tail.png"))

        probe = written[0]
        self.assertNotEqual(probe, os.path.join(self.out, "tail.png"))
        self.assertFalse(os.path.exists(probe), "the probe frame was left on disk")


class NotifyClientTests(ApiTests):
    """Who the server is told to send a segment's events to.

    ComfyUI addresses `execution_start`, `executing`, `progress`, `executed`,
    `execution_error` and the preview node's frames to the socket named in
    `extra_data["client_id"]`, and drops them when no socket carries that id
    (`server.send_json`). A chain submitted under the plugin's own name is
    therefore invisible: the phone watched a percentage that never moved and
    never saw a picture, for sixteen minutes at a time.
    """

    def submit_extra(self, client_id):
        captured = {}

        class Queue:
            def put(self, item):
                captured["item"] = item

        class Server:
            number = 7
            prompt_queue = Queue()

        execution = mock.Mock()
        execution.validate_prompt = mock.AsyncMock(return_value=(True, None, ["1"]))
        with mock.patch.dict(sys.modules, {"execution": execution}), \
                mock.patch.object(runner, "_server", lambda: Server()):
            asyncio.run(runner.submit({"1": {"class_type": "X"}}, "p-1", client_id))
        return captured["item"][3]

    def test_a_segment_goes_to_the_queue_under_the_phone_s_socket(self):
        extra = self.submit_extra("comfychair_android_abc")
        self.assertEqual(extra["client_id"], "comfychair_android_abc")

    def test_a_caller_that_says_nothing_keeps_the_old_name(self):
        # No socket carries this id, so this is the silent case — but it is what a
        # 1.3.12 phone asks for, and changing it would be inventing an id.
        extra = self.submit_extra(None)
        self.assertEqual(extra["client_id"], runner.RELAY_FALLBACK_CLIENT)

    def chain_body(self, **extra):
        open(os.path.join(self.inp, "a.png"), "wb").close()
        body = {
            "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
            "plan": [{"prompt": "p1", "references": ["a.png"], "seed": 1}],
            "numbering": {"prefix": "pp"},
        }
        body.update(extra)
        return body

    def test_the_notified_socket_is_written_down_with_the_chain(self):
        patches = [mock.patch.object(self.api.runner.RUNNER, "records", {}),
                   mock.patch.object(self.api.runner.RUNNER, "_loaded", True),
                   mock.patch.object(self.api.runner.RUNNER, "ensure_started", lambda: None)]
        for patch in patches:
            patch.start()
        try:
            response = asyncio.run(self.api.create_chain(
                self.Request(self.chain_body(notifyClientId="comfychair_android_abc"))))
            self.assertEqual(response.status, 200, response.text)
            stored = self.api.runner.RUNNER.records.get("c1")
            self.assertEqual(stored["notifyClientId"], "comfychair_android_abc")
        finally:
            for patch in reversed(patches):
                patch.stop()

    def test_a_notified_socket_that_is_not_a_string_is_refused(self):
        response = asyncio.run(self.api.create_chain(
            self.Request(self.chain_body(notifyClientId={"id": "x"}))))
        self.assertEqual(response.status, 400)
        self.assertEqual(self.body(response)["error"], "bad_notify_client")

    def test_the_same_chain_from_a_new_socket_follows_the_newest_id(self):
        # An app reinstall regenerates the id. The stored chain is still this chain,
        # but frames sent to the old socket reach nobody.
        stored = self.record("c1", count=1)
        stored["plan"] = [{"prompt": "p1", "params": {}, "references": ["a.png"],
                           "seed": 1, "startImage": None, "graph": None}]
        stored["numbering"] = {"prefix": "pp"}
        stored["policy"] = {}
        stored["notifyClientId"] = "old-socket"
        stored["planHash"] = self.api._plan_digest(
            "itv_h3_mobile_r2v", "", stored["plan"], stored["numbering"], stored["policy"])
        stored["planHashVersion"] = self.api.PLAN_DIGEST_VERSION
        patches = [mock.patch.object(self.api.runner.RUNNER, "records", {"c1": stored}),
                   mock.patch.object(self.api.runner.RUNNER, "_loaded", True),
                   mock.patch.object(self.api.runner.RUNNER, "ensure_started", lambda: None)]
        for patch in patches:
            patch.start()
        try:
            response = asyncio.run(self.api.create_chain(
                self.Request(self.chain_body(notifyClientId="new-socket"))))
            self.assertEqual(response.status, 200, response.text)
            self.assertTrue(self.body(response)["duplicate"])
            self.assertEqual(stored["notifyClientId"], "new-socket")
        finally:
            for patch in reversed(patches):
                patch.stop()


class AuditFix1315Tests(Scratch):
    """The 1.3.15 audit batch, one regression per fix.

    - `_unique_prefix` never falls back to a name that is already taken;
    - ffmpeg / ffprobe are found in a portable install's bundled folders;
    - probing a candidate tail position costs one ffmpeg start, not two;
    - a custom video saver node counts as a video output;
    - deleting a finished chain with its outputs also clears its own tail folder,
      unless another chain still starts from a picture inside it.
    """

    def test_unique_prefix_never_falls_back_to_a_taken_name(self):
        from h3relay import api
        records = [self.record("c0", count=1, numbering={"auto": True, "prefix": "proj"})]
        records += [self.record("c%d" % index, count=1,
                                numbering={"auto": True, "prefix": "proj-%d" % index})
                    for index in range(2, 1000)]
        with mock.patch.object(runner.RUNNER, "ordered", lambda: records):
            self.assertEqual(api._unique_prefix("proj"), "proj-1000")

    def test_a_portable_install_finds_its_bundled_ffmpeg(self):
        from h3relay import frame
        root = os.path.join(self.folder, "ComfyUI")
        folder = os.path.join(root, "ffmpeg", "bin")
        os.makedirs(folder)
        binary = os.path.join(folder, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        with open(binary, "wb") as handle:
            handle.write(b"x")
        with mock.patch.object(frame.shutil, "which", lambda name: None), \
                mock.patch.object(frame, "_comfy_root", lambda: root):
            self.assertEqual(frame.find_tool("ffmpeg"), binary)
            self.assertEqual(frame.find_tool("ffprobe"), "")

    def test_an_explicit_override_is_used_before_the_bundled_folders(self):
        from h3relay import frame
        override = os.path.join(self.folder, "my-ffmpeg")
        with open(override, "wb") as handle:
            handle.write(b"x")
        with mock.patch.object(frame.shutil, "which", lambda name: None), \
                mock.patch.dict(os.environ, {"H3RELAY_FFMPEG": override}):
            self.assertEqual(frame.find_tool("ffmpeg"), override)

    def test_a_grey_sample_is_measured_without_starting_ffmpeg_again(self):
        from h3relay import frame
        sample = os.path.join(self.folder, "probe.gray")
        with open(sample, "wb") as handle:
            handle.write(bytes([100]) * (frame.SAMPLE * frame.SAMPLE))
        with mock.patch.object(frame, "_run", side_effect=AssertionError("ffmpeg was started")):
            self.assertAlmostEqual(frame._average_brightness(sample), 100.0, places=3)
        self.assertEqual(frame._average_brightness(os.path.join(self.folder, "gone.gray")), -1.0)

    def test_a_candidate_tail_position_costs_one_ffmpeg_start(self):
        from h3relay import frame
        video = os.path.join(self.out, "v.mp4")
        with open(video, "wb") as handle:
            handle.write(b"v")
        calls = []

        def grab(source, position, target, extra=()):
            calls.append((position, list(extra)))
            with open(target, "wb") as handle:
                handle.write(bytes([100]) * (frame.SAMPLE * frame.SAMPLE))
            return True

        with mock.patch.object(frame, "duration_seconds", lambda path: 10.0), \
                mock.patch.object(frame, "_grab", grab), \
                mock.patch.object(runner.config, "BASE_DIR", self.folder):
            report = frame.extract_tail(video, os.path.join(self.out, "tail.png"))

        # The first candidate is bright: one grey probe, then the one final cut.
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], frame._GREY_SAMPLE)
        self.assertAlmostEqual(report["atSeconds"], 9.85, places=3)

    def test_a_custom_video_saver_counts_as_a_video_output(self):
        self.assertTrue(graph.is_video_output(
            {"class_type": "SaveVideoH264", "inputs": {"filename_prefix": "x"}}))
        self.assertTrue(graph.is_video_output(
            {"class_type": "VHS_VideoCombine", "inputs": {"filename_prefix": "x"}}))
        self.assertFalse(graph.is_video_output(
            {"class_type": "SaveImage", "inputs": {"filename_prefix": "x"}}))
        self.assertFalse(graph.is_video_output(
            {"class_type": "PreviewVideo", "inputs": {"filename_prefix": "x"}}))
        self.assertFalse(graph.is_video_output(
            {"class_type": "SaveAnimatedWEBP", "inputs": {"filename_prefix": "x"}}))
        self.assertFalse(graph.is_video_output(
            {"class_type": "SaveVideoH264", "inputs": {"video": ["1", 0]}}))

    def _tail(self, chain_id="c1"):
        folder = os.path.join(self.inp, "h3_tails", chain_id, "segment_001")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "v001.png")
        with open(path, "wb") as handle:
            handle.write(b"png")
        return path

    def _with_tail(self, case, chain_id="c1"):
        record = store.save(self.record(chain_id, count=1))
        case.records[chain_id] = record
        record["state"] = store.DONE
        record["segs"][0].update({
            "state": runner.SEG_DONE,
            "tailVersions": [{"id": "v001",
                              "file": "h3_tails/%s/segment_001/v001.png" % chain_id}],
        })
        return record

    def test_deleting_outputs_also_removes_this_chains_tail_folder(self):
        case = self.case()
        self._with_tail(case, "c1")
        tail_png = self._tail("c1")

        outcome = case.forget("c1", True)

        self.assertTrue(outcome["removed"])
        self.assertEqual(outcome["tailsRemoved"], 1)
        self.assertFalse(os.path.exists(tail_png))
        self.assertFalse(os.path.isdir(os.path.join(self.inp, "h3_tails", "c1")))

    def test_deleting_only_the_record_keeps_the_tail_folder(self):
        case = self.case()
        self._with_tail(case, "c1")
        tail_png = self._tail("c1")

        outcome = case.forget("c1", False)

        self.assertTrue(outcome["removed"])
        self.assertEqual(outcome["tailsRemoved"], 0)
        self.assertTrue(os.path.exists(tail_png))

    def test_a_tail_folder_another_chain_branches_from_is_kept(self):
        case = self.case()
        self._with_tail(case, "c1")
        other = self.record("c2", count=1)
        other["branchStart"] = {"chainId": "c1", "segment": 1,
                                "tail": "h3_tails/c1/segment_001/v001.png"}
        case.records["c2"] = other
        tail_png = self._tail("c1")

        outcome = case.forget("c1", True)

        self.assertTrue(outcome["removed"])
        self.assertEqual(outcome["tailsRemoved"], 0)
        self.assertTrue(os.path.exists(tail_png))
        shared = [item for item in outcome["skipped"] if item["reason"] == "shared"]
        self.assertEqual(shared[0]["chainId"], "c2")


class ProjectFolder1316Tests(Scratch):
    """One folder per project under output/, named after the project (1.3.16).

    - a new chain writes its videos under `output/<project>/`, so the segments of one
      project sit together instead of in the output root beside everything else;
    - a chain accepted before 1.3.16 has no folder and stays flat, so no project moves
      mid-run;
    - a saver that was never seen to make a folder of the prefix keeps the flat name;
    - deleting a project with its outputs also removes the folder, but only when empty.
    """

    def write(self, *parts, payload=b"v"):
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(payload)
        return path

    def submitted(self, ordered, prefix="我的连拍"):
        from h3relay import api
        open(os.path.join(self.inp, "a.png"), "wb").close()
        added = []
        with mock.patch.object(api.runner.RUNNER, "add",
                               lambda record: added.append(record) or record), \
                mock.patch.object(api.runner.RUNNER, "ensure_started", lambda: None), \
                mock.patch.object(api.runner.RUNNER, "ordered", lambda: ordered):
            response = asyncio.run(api.create_chain(ApiTests.Request({
                "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
                "plan": [{"prompt": "p1", "references": ["a.png"], "seed": 1}],
                "numbering": {"prefix": prefix}})))
        return response, added

    def test_a_new_chain_is_filed_under_its_project_name(self):
        response, added = self.submitted([])
        self.assertEqual(response.status, 200, response.text)
        numbering = added[0]["numbering"]
        self.assertEqual(numbering["folder"], "我的连拍")
        self.assertEqual(numbering["folder"], numbering["prefix"])

    def test_a_reused_name_takes_its_suffix_into_the_folder_too(self):
        response, added = self.submitted([{"numbering": {"prefix": "我的连拍"}}])
        self.assertEqual(response.status, 200, response.text)
        numbering = added[0]["numbering"]
        self.assertEqual(numbering["prefix"], "我的连拍-2")
        self.assertEqual(numbering["folder"], "我的连拍-2")

    def test_a_template_chain_writes_into_its_project_folder(self):
        record = self.record("c1", count=1,
                             numbering={"auto": True, "prefix": "pp", "folder": "pp"})
        built = self.case()._graph_for(record, 1)
        savers = [node for node in built.values()
                  if node.get("class_type") == "VHS_VideoCombine"]
        self.assertEqual(savers[0]["inputs"]["filename_prefix"], "pp/pp_01")

    def test_the_turbo_template_gets_the_folder_through_its_string_node(self):
        record = self.record("c1", count=1, templateId="itv_h3_mobile_r2v_turbo",
                             numbering={"auto": True, "prefix": "pp", "folder": "pp"})
        built = self.case()._graph_for(record, 1)
        self.assertEqual(built["73"]["inputs"]["value"], "pp/pp_01")

    def test_a_chain_from_before_the_folder_stays_flat(self):
        record = self.record("c1", count=1, numbering={"auto": True, "prefix": "pp"})
        built = self.case()._graph_for(record, 1)
        savers = [node for node in built.values()
                  if node.get("class_type") == "VHS_VideoCombine"]
        self.assertEqual(savers[0]["inputs"]["filename_prefix"], "pp_01")

    def test_a_brought_graph_files_only_savers_that_make_a_folder(self):
        record = self.record("c1", count=1,
                             numbering={"auto": True, "prefix": "pp", "folder": "pp"})
        record["plan"][0]["graph"] = {
            "1": {"class_type": "VHS_VideoCombine", "inputs": {"filename_prefix": "x"}},
            "2": {"class_type": "SaveVideoH264", "inputs": {"filename_prefix": "x"}},
        }
        built = self.case()._graph_for(record, 1)
        self.assertEqual(built["1"]["inputs"]["filename_prefix"], "pp/pp_01")
        self.assertEqual(built["2"]["inputs"]["filename_prefix"], "pp_01")

    def test_a_video_in_the_project_folder_is_adopted_after_a_restart(self):
        case = self.case()
        record = store.save(self.record(
            count=1, numbering={"auto": True, "prefix": "pp", "folder": "pp"}))
        case.records[record["chainId"]] = record
        seg = record["segs"][0]
        seg.update({"state": runner.SEG_QUEUED, "attemptId": "a001"})
        name = graph.segment_prefix(record["numbering"], 1, "a001") + "0001.mp4"
        self.write(self.out, "pp", name)

        self.assertTrue(case._adopt_from_disk(record, seg))

        self.assertEqual(seg["videoSubfolder"], "pp")
        self.assertEqual(seg["video"], "pp/" + name)

    def test_deleting_a_project_with_its_outputs_takes_the_empty_folder(self):
        case = self.case()
        record = store.save(self.record(
            count=1, numbering={"auto": True, "prefix": "pp", "folder": "pp"}))
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        video = self.write(self.out, "pp", "pp_01_0001.mp4")
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "pp/pp_01_0001.mp4",
                                  "videoName": "pp_01_0001.mp4", "videoSubfolder": "pp",
                                  "videoType": "output"})

        outcome = case.forget(record["chainId"], True)

        self.assertTrue(outcome["removed"])
        self.assertEqual(outcome["files"], ["pp/pp_01_0001.mp4"])
        self.assertFalse(os.path.exists(video))
        self.assertFalse(os.path.isdir(os.path.join(self.out, "pp")))

    def test_a_folder_holding_anything_else_stays(self):
        case = self.case()
        record = store.save(self.record(
            count=1, numbering={"auto": True, "prefix": "pp", "folder": "pp"}))
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        self.write(self.out, "pp", "pp_01_0001.mp4")
        kept = self.write(self.out, "pp", "mine.txt", payload=b"keep me")
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "pp/pp_01_0001.mp4",
                                  "videoName": "pp_01_0001.mp4", "videoSubfolder": "pp",
                                  "videoType": "output"})

        outcome = case.forget(record["chainId"], True)

        self.assertTrue(outcome["removed"])
        self.assertTrue(os.path.exists(kept))
        self.assertTrue(os.path.isdir(os.path.join(self.out, "pp")))

    def test_a_folder_name_can_never_climb_out_of_output(self):
        self.assertEqual(graph.project_folder({"folder": "../x"}), "x")
        # Since 1.3.17 a slash between names is a level, not a character to replace.
        self.assertEqual(graph.project_folder({"folder": "a/b"}), "a/b")
        self.assertEqual(graph.project_folder({"folder": "a\\b"}), "a_b")
        record = self.record("c1", count=1,
                             numbering={"auto": True, "prefix": "pp", "folder": "../evil"})
        folder = self.case()._project_folder(record)
        self.assertEqual(os.path.dirname(folder), os.path.realpath(self.out))


class ProjectFolder1317Tests(Scratch):
    """Series / chapter / project output folders (1.3.17).

    - a project inside a chapter is filed under `output/<series>/<chapter>/<project>/`;
    - only siblings are deduplicated: another chapter may hold the same project name;
    - a series or chapter is matched by id, so renaming it never moves its folder;
    - a standalone project, or a chain from an old phone, stays one level under output/;
    - deleting a chain with its outputs walks the empty folders up, and stops at
      output/ itself or at any folder that still holds something.
    """

    def write(self, *parts, payload=b"v"):
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(payload)
        return path

    def submit(self, ordered, numbering):
        from h3relay import api
        if not os.path.exists(os.path.join(self.inp, "a.png")):
            open(os.path.join(self.inp, "a.png"), "wb").close()
        added = []
        with mock.patch.object(api.runner.RUNNER, "add",
                               lambda record: added.append(record) or record), \
                mock.patch.object(api.runner.RUNNER, "ensure_started", lambda: None), \
                mock.patch.object(api.runner.RUNNER, "ordered", lambda: ordered):
            response = asyncio.run(api.create_chain(ApiTests.Request({
                "chainId": "c1", "templateId": "itv_h3_mobile_r2v", "segments": 1,
                "plan": [{"prompt": "p1", "references": ["a.png"], "seed": 1}],
                "numbering": numbering})))
        return response, added

    def existing(self, folder, series_id="s1", chapter_id="ch1"):
        return {"chainId": "old", "numbering": {"prefix": folder.split("/")[-1],
                                                "folder": folder,
                                                "seriesId": series_id,
                                                "chapterId": chapter_id}}

    def test_a_project_inside_a_chapter_gets_three_levels(self):
        response, added = self.submit([], {"prefix": "第1集", "seriesId": "s1",
                                           "series": "长剧", "chapterId": "ch1",
                                           "chapter": "开端"})
        self.assertEqual(response.status, 200, response.text)
        numbering = added[0]["numbering"]
        self.assertEqual(numbering["folder"], "长剧/开端/第1集")
        self.assertEqual(numbering["prefix"], "第1集")

    def test_a_reused_name_in_one_chapter_gets_a_suffix(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "第1集", "seriesId": "s1",
                                                "series": "长剧", "chapterId": "ch1",
                                                "chapter": "开端"})
        self.assertEqual(response.status, 200, response.text)
        numbering = added[0]["numbering"]
        self.assertEqual(numbering["prefix"], "第1集-2")
        self.assertEqual(numbering["folder"], "长剧/开端/第1集-2")

    def test_the_same_name_in_another_chapter_is_left_alone(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "第1集", "seriesId": "s1",
                                                "series": "长剧", "chapterId": "ch2",
                                                "chapter": "发展"})
        self.assertEqual(response.status, 200, response.text)
        numbering = added[0]["numbering"]
        self.assertEqual(numbering["prefix"], "第1集")
        self.assertEqual(numbering["folder"], "长剧/发展/第1集")

    def test_another_series_with_the_same_name_is_numbered(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "第1集", "seriesId": "s2",
                                                "series": "长剧", "chapterId": "chX",
                                                "chapter": "开端"})
        self.assertEqual(response.status, 200, response.text)
        numbering = added[0]["numbering"]
        self.assertEqual(numbering["folder"], "长剧-2/开端/第1集")

    def test_another_chapter_with_the_same_name_in_one_series_is_numbered(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "第1集", "seriesId": "s1",
                                                "series": "长剧", "chapterId": "ch2",
                                                "chapter": "开端"})
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(added[0]["numbering"]["folder"], "长剧/开端-2/第1集")

    def test_renaming_a_series_or_chapter_keeps_its_folder(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "第2集", "seriesId": "s1",
                                                "series": "长剧（改）", "chapterId": "ch1",
                                                "chapter": "开端（改）"})
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(added[0]["numbering"]["folder"], "长剧/开端/第2集")

    def test_a_project_without_a_chapter_stays_under_the_series(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "番外", "seriesId": "s1",
                                                "series": "长剧"})
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(added[0]["numbering"]["folder"], "长剧/番外")

    def test_a_standalone_chain_stays_one_level(self):
        response, added = self.submit([], {"prefix": "独立项目"})
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(added[0]["numbering"]["folder"], "独立项目")

    def test_a_standalone_name_never_shares_a_folder_with_a_series(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "长剧"})
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(added[0]["numbering"]["folder"], "长剧-2")

    def test_an_old_phone_that_names_no_series_stays_flat(self):
        ordered = [self.existing("长剧/开端/第1集")]
        response, added = self.submit(ordered, {"prefix": "第1集", "series": "长剧",
                                                "chapter": "开端"})
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(added[0]["numbering"]["folder"], "第1集")

    def test_a_legacy_project_folder_blocks_a_series_of_the_same_name(self):
        ordered = [{"chainId": "old", "numbering": {"prefix": "长剧", "folder": "长剧"}}]
        response, added = self.submit(ordered, {"prefix": "第1集", "seriesId": "s9",
                                                "series": "长剧", "chapterId": "c9",
                                                "chapter": "章"})
        self.assertEqual(response.status, 200, response.text)
        self.assertEqual(added[0]["numbering"]["folder"], "长剧-2/章/第1集")

    def test_a_nested_folder_reaches_the_savers(self):
        record = self.record("c1", count=1,
                             numbering={"auto": True, "prefix": "pp", "folder": "剧/章/pp"})
        built = self.case()._graph_for(record, 1)
        savers = [node for node in built.values()
                  if node.get("class_type") == "VHS_VideoCombine"]
        self.assertEqual(savers[0]["inputs"]["filename_prefix"], "剧/章/pp/pp_01")

    def test_a_folder_deeper_than_three_levels_is_trimmed_to_three(self):
        self.assertEqual(graph.project_folder({"folder": "a/b/c/d"}), "a/b/c")
        record = self.record("c1", count=1,
                             numbering={"auto": True, "prefix": "pp", "folder": "a/b/c/d"})
        folder = self.case()._project_folder(record)
        self.assertEqual(folder, os.path.join(os.path.realpath(self.out), "a", "b", "c"))

    def test_deleting_a_chain_walks_the_empty_folders_up(self):
        case = self.case()
        record = store.save(self.record(
            count=1, numbering={"auto": True, "prefix": "pp", "folder": "剧/章/pp"}))
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        video = self.write(self.out, "剧", "章", "pp", "pp_01_0001.mp4")
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "剧/章/pp/pp_01_0001.mp4",
                                  "videoName": "pp_01_0001.mp4", "videoSubfolder": "剧/章/pp",
                                  "videoType": "output"})

        outcome = case.forget(record["chainId"], True)

        self.assertTrue(outcome["removed"])
        self.assertEqual(outcome["files"], ["剧/章/pp/pp_01_0001.mp4"])
        self.assertFalse(os.path.exists(video))
        self.assertFalse(os.path.isdir(os.path.join(self.out, "剧", "章", "pp")))
        self.assertFalse(os.path.isdir(os.path.join(self.out, "剧", "章")))
        self.assertFalse(os.path.isdir(os.path.join(self.out, "剧")))
        self.assertTrue(os.path.isdir(self.out))

    def test_a_chapter_folder_with_another_project_stays(self):
        case = self.case()
        record = store.save(self.record(
            count=1, numbering={"auto": True, "prefix": "pp", "folder": "剧/章/pp"}))
        case.records[record["chainId"]] = record
        record["state"] = store.DONE
        self.write(self.out, "剧", "章", "pp", "pp_01_0001.mp4")
        kept = self.write(self.out, "剧", "章", "other", "keep.mp4")
        record["segs"][0].update({"state": runner.SEG_DONE, "video": "剧/章/pp/pp_01_0001.mp4",
                                  "videoName": "pp_01_0001.mp4", "videoSubfolder": "剧/章/pp",
                                  "videoType": "output"})

        outcome = case.forget(record["chainId"], True)

        self.assertTrue(outcome["removed"])
        self.assertTrue(os.path.exists(kept))
        self.assertFalse(os.path.isdir(os.path.join(self.out, "剧", "章", "pp")))
        self.assertTrue(os.path.isdir(os.path.join(self.out, "剧", "章")))
        self.assertTrue(os.path.isdir(os.path.join(self.out, "剧")))


_PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
        b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01"
        b"\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82")


if __name__ == "__main__":
    unittest.main()



