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

    def test_summary_shape(self):
        record = store.save(self.record())
        short = store.summary(record)
        self.assertNotIn("segments", short)
        self.assertEqual(short["of"], 2)
        for key in ("cancelRequested", "needsReview", "pauseRequested", "stopRequested", "schemaVersion"):
            self.assertIn(key, short)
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

        async def fake_submit(prompt, prompt_id=None):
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
    def wait(self, case, record, seq_history, seq_live, **patches):
        history = list(seq_history)
        live = list(seq_live)

        def fake_history(prompt_id):
            return history.pop(0) if history else (runner.ABSENT, None)

        def fake_live(prompt_id):
            return live.pop(0) if live else runner.ABSENT

        with mock.patch.object(runner, "_history", fake_history), \
                mock.patch.object(runner, "_live", fake_live), \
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
        case = self.case()
        record = store.save(self.record())
        case.records[record["chainId"]] = record
        record["state"] = store.RUNNING
        record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p1"})
        with mock.patch.object(runner, "_queue", FakeQueue), \
                mock.patch.object(runner, "_live", lambda pid: runner.ABSENT):
            outcome = case.stop(record["chainId"], True)
        self.assertEqual(outcome["state"], store.STOPPED)
        self.assertFalse(outcome["cancelRequested"])
        self.assertEqual(outcome["segs"][0]["state"], runner.SEG_STOPPED)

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


if __name__ == "__main__":
    unittest.main()



