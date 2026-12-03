"""Reproduces three claims from the 1.3.0 review against the real code.

Not a test: nothing here asserts. It prints what the plugin actually does, so the
audit can quote a measurement instead of a reading.
"""

import asyncio
import importlib.util
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
PKG = os.path.join(PLUGIN, "h3relay")
sys.path.insert(0, PLUGIN)

_spec = importlib.util.spec_from_file_location(
    "h3relay", os.path.join(PKG, "__init__.py"), submodule_search_locations=[PKG])
_module = importlib.util.module_from_spec(_spec)
sys.modules["h3relay"] = _module
_spec.loader.exec_module(_module)

from h3relay import config, events, runner, store, tail as tails  # noqa: E402

FOLDER = tempfile.mkdtemp(prefix="h3r-audit-")
OUT = os.path.join(FOLDER, "output")
INP = os.path.join(FOLDER, "input")
os.makedirs(OUT, exist_ok=True)
os.makedirs(INP, exist_ok=True)

config.BASE_DIR = FOLDER
store.config.CHAINS_PATH = FOLDER
runner.config.CHAINS_PATH = FOLDER
runner.config.output_dir = lambda: OUT
runner.config.input_dir = lambda: INP
config.input_dir = lambda: INP
events.folder = lambda: FOLDER


def plan(count=3):
    return [{"prompt": "p%d" % i, "params": {}, "references": ["a.png"], "seed": i}
            for i in range(1, count + 1)]


def probe_tail_paths():
    print("== 1. tail paths for two segments of the same chain ==")
    seg1 = {"index": 1, "tailVersions": []}
    seg2 = {"index": 2, "tailVersions": []}
    v1, p1 = tails.reserve("chainA", seg1, "auto")
    open(p1, "wb").write(b"first")
    tails.register("chainA", seg1, v1, "auto")
    v2, p2 = tails.reserve("chainA", seg2, "auto")
    print("  segment 1 ->", v1, os.path.relpath(p1, INP))
    print("  segment 2 ->", v2, os.path.relpath(p2, INP))
    print("  same file:", os.path.abspath(p1) == os.path.abspath(p2))
    open(p2, "wb").write(b"second")
    print("  segment 1's file now holds:", open(p1, "rb").read())


def probe_retry_past_protection():
    print("== 2. retry on a chain that awaits a human ==")
    record = store.new_record("chainB", "itv_h3_mobile_r2v", "x", plan(), {}, {})
    record["state"] = store.FAILED
    record["needsReview"] = True
    record["storageFailed"] = True
    record["segs"][0].update({"state": runner.SEG_UNKNOWN, "promptId": "p-old"})
    case = runner.Runner()
    case._loaded = True
    case.records = {"chainB": record}
    case.ensure_started = lambda: None
    print("  before: needsReview=%s storageFailed=%s state=%s seg0=%s promptId=%s"
          % (record["needsReview"], record["storageFailed"], record["state"],
             record["segs"][0]["state"], record["segs"][0]["promptId"]))
    result = case.retry_segment("chainB", 1)
    print("  retry accepted:", result.get("ok"))
    print("  after:  needsReview=%s storageFailed=%s state=%s seg0=%s promptId=%s"
          % (record["needsReview"], record["storageFailed"], record["state"],
             record["segs"][0]["state"], record["segs"][0]["promptId"]))


def probe_cancel_ignores_history():
    print("== 3. hard stop while the prompt has already finished ==")
    record = store.new_record("chainC", "itv_h3_mobile_r2v", "x", plan(), {}, {})
    record["state"] = store.RUNNING
    record["segs"][0].update({"state": runner.SEG_RUNNING, "promptId": "p-done",
                              "receipted": True})
    case = runner.Runner()
    case._loaded = True
    case.records = {"chainC": record}

    class Queue:
        def interrupt_if_running(self, prompt_id):
            return True

        def delete_queue_item(self, predicate):
            return True

    finished = {"status": {"status_str": "success"},
                "outputs": {"9": {"gifs": [{"filename": "seg1.mp4", "subfolder": "",
                                            "type": "output"}]}}}

    runner._queue = Queue
    runner._live = lambda prompt_id: runner.ABSENT
    runner._history = lambda prompt_id: (runner.FOUND, finished)
    events.log = lambda *a, **k: None

    before = (record["segs"][0]["state"], record["segs"][0].get("video"))
    result = case.stop("chainC", True)
    after = (record["segs"][0]["state"], record["segs"][0].get("video"))
    print("  before stop: seg state=%s video=%s" % before)
    print("  chain state after stop:", (result or {}).get("state"))
    print("  after stop:  seg state=%s video=%s" % after)
    print("  history said success, record kept the video:", after[1] is not None)


if __name__ == "__main__":
    probe_tail_paths()
    probe_retry_past_protection()
    probe_cancel_ignores_history()

def probe_restart_with_video_on_disk():
    print("== 4. restart while the video is already recorded, extraction unfinished ==")
    record = store.new_record("chainD", "itv_h3_mobile_r2v", "x", plan(), {}, {})
    record["state"] = store.QUEUED
    record["restartCheck"] = True
    seg = record["segs"][0]
    seg.update({"state": runner.SEG_EXTRACTING, "promptId": "p-gone", "receipted": True,
                "video": "seg1.mp4", "videoType": "output", "videoName": "seg1.mp4"})
    open(os.path.join(OUT, "seg1.mp4"), "wb").write(b"video")
    runner._history = lambda prompt_id: (runner.ABSENT, None)
    runner._live = lambda prompt_id: runner.ABSENT
    case = runner.Runner()
    case._loaded = True
    case.records = {"chainD": record}
    print("  video recorded and on disk:", os.path.isfile(os.path.join(OUT, "seg1.mp4")))
    print("  verdict:", case._resolve_restart(record, seg))


def probe_retry_scope():
    print("== 5. retry segment 2 of a finished 3-segment chain ==")
    record = store.new_record("chainE", "itv_h3_mobile_r2v", "x", plan(), {}, {})
    record["state"] = store.DONE
    for seg in record["segs"]:
        seg.update({"state": runner.SEG_DONE, "video": "seg%d.mp4" % seg["index"]})
    case = runner.Runner()
    case._loaded = True
    case.records = {"chainE": record}
    case.ensure_started = lambda: None
    print("  before:", [seg["state"] for seg in record["segs"]])
    result = case.retry_segment("chainE", 2)
    print("  accepted:", result.get("ok"), "(no mode parameter exists)")
    print("  after: ", [seg["state"] for seg in record["segs"]], "current =", record["currentSegment"])


def probe_probe_fallback():
    print("== 6. integrity when ffprobe is missing but ffmpeg is installed ==")
    from h3relay import integrity
    calls = []

    def fake_which(name):
        if name == "ffprobe":
            return None
        return "ffmpeg.exe" if name == "ffmpeg" else None

    real_ffmpeg = integrity._probe_ffmpeg

    def tracked_ffmpeg(path):
        calls.append(path)
        return real_ffmpeg(path)

    integrity.shutil.which = fake_which
    integrity._probe_ffmpeg = tracked_ffmpeg
    target = os.path.join(OUT, "probe.mp4")
    open(target, "wb").write(b"not a video")
    data, problem = integrity._probe(target)
    print("  ffmpeg fallback attempted:", bool(calls))
    print("  result:", data, problem)


probe_restart_with_video_on_disk()
probe_retry_scope()
probe_probe_fallback()
