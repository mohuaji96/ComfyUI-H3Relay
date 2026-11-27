"""The chain engine.

One queue, first come first served, one chain at a time. Inside a chain the
segments are strictly sequential — the next one cannot start until the previous
one produced the frame it begins from. Ordinary jobs the user sends meanwhile are
not touched: this process submits one segment, waits, and submits the next, so
anything else simply lands between two segments.

A segment that fails stops the chain; everything already generated is kept.
"""

import asyncio
import copy
import json
import os
import time
import uuid

from . import config, frame, graph, store, templates

POLL_SECONDS = 2.0
LOST_GRACE_SECONDS = 20.0
DEFAULT_SEGMENT_TIMEOUT = 3600.0


def _timeout_seconds(record: dict) -> float:
    return float((record.get("policy") or {}).get("segmentTimeoutSec") or DEFAULT_SEGMENT_TIMEOUT)


class SubmitError(RuntimeError):
    pass


def _queue():
    from server import PromptServer  # type: ignore

    return PromptServer.instance.prompt_queue


def _server():
    from server import PromptServer  # type: ignore

    return PromptServer.instance


def _history(prompt_id: str):
    try:
        entry = _queue().get_history(prompt_id=prompt_id).get(prompt_id)
    except Exception:
        return None
    return entry


def _live(prompt_id: str) -> bool:
    """Still queued or currently running."""
    try:
        running, queued = _queue().get_current_queue_volatile()
    except Exception:
        return True
    for item in list(running) + list(queued):
        try:
            if item[1] == prompt_id:
                return True
        except (TypeError, IndexError):
            continue
    return False


def _status(entry: dict) -> str:
    status = entry.get("status") or {}
    if status.get("status_str") == "error":
        return "error"
    if status.get("status_str") == "success" or status.get("completed"):
        return "success"
    return "error"


def _collect_files(value, found) -> None:
    if isinstance(value, dict):
        if "filename" in value and isinstance(value.get("filename"), str):
            found.append(value)
        else:
            for item in value.values():
                _collect_files(item, found)
    elif isinstance(value, list):
        for item in value:
            _collect_files(item, found)


VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".mkv")


def _video_of(entry: dict) -> dict | None:
    found: list[dict] = []
    _collect_files(entry.get("outputs") or {}, found)
    for item in found:
        if item["filename"].lower().endswith(VIDEO_SUFFIXES):
            return item
    return None


def _absolute(item: dict) -> str:
    folder = config.output_dir()
    if item.get("type") == "temp":
        folder = os.path.join(os.path.dirname(config.output_dir()), "temp")
    return os.path.join(folder, item.get("subfolder") or "", item["filename"])


async def submit(prompt: dict) -> str:
    """Hand one segment to ComfyUI's own queue, exactly as its /prompt route does."""
    import execution  # type: ignore

    server = _server()
    prompt_id = str(uuid.uuid4())
    # The third argument is the partial-execution filter; ComfyUI has no default for
    # it, and calling with two arguments raises before anything reaches the queue.
    valid = await execution.validate_prompt(prompt_id, prompt, None)
    if not valid[0]:
        detail = json.dumps(valid[1], ensure_ascii=False)[:800]
        raise SubmitError(detail or "the server rejected the graph")
    extra = {"client_id": "h3relay", "create_time": int(time.time() * 1000)}
    number = server.number
    server.number += 1
    server.prompt_queue.put((number, prompt_id, prompt, extra, valid[2], {}))
    return prompt_id


class Runner:
    def __init__(self) -> None:
        self.records: dict[str, dict] = {}
        self.active: str | None = None
        self._task: asyncio.Task | None = None
        self._loaded = False

    # -- bookkeeping -------------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return
        for record in store.all_records():
            self.records[record["chainId"]] = record
        self._loaded = True

    def ensure_started(self) -> None:
        self.load()
        if self._task is None or self._task.done():
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(self._loop())

    def get(self, chain_id: str) -> dict | None:
        self.load()
        return self.records.get(chain_id)

    def ordered(self) -> list[dict]:
        self.load()
        return sorted(self.records.values(), key=lambda item: item.get("createdAt") or 0)

    def add(self, record: dict) -> dict:
        self.load()
        self.records[record["chainId"]] = record
        return store.save(record)

    def _save(self, record: dict) -> dict:
        return store.save(record)

    # -- control -----------------------------------------------------------
    def pause(self, chain_id: str) -> dict | None:
        record = self.get(chain_id)
        if not record or record["state"] in (store.DONE, store.FAILED, store.STOPPED):
            return record
        if self._generating(record):
            # A segment is already on the GPU and cannot be halved: what a pause can
            # stop is the next segment. Say so honestly — the chain keeps reporting
            # "running" and carries a request that `_run` honours the moment this
            # segment's video is in. Reporting "paused" now would claim the card is
            # idle while it is still working.
            record["pauseRequested"] = True
            return self._save(record)
        record["state"] = store.PAUSED
        record["pauseRequested"] = False
        return self._save(record)

    def resume(self, chain_id: str) -> dict | None:
        record = self.get(chain_id)
        if not record:
            return record
        if record.get("pauseRequested"):
            # The segment is still generating; withdrawing the request is the whole
            # of "continue".
            record["pauseRequested"] = False
            return self._save(record)
        if record["state"] != store.PAUSED:
            return record
        record["state"] = store.RUNNING if record["chainId"] == self.active else store.QUEUED
        return self._save(record)

    def _generating(self, record: dict) -> bool:
        return any(seg.get("state") == "running" for seg in record.get("segs") or [])

    def stop(self, chain_id: str, cancel_current: bool = False) -> dict | None:
        record = self.get(chain_id)
        if not record:
            return None
        if record["state"] in (store.DONE, store.FAILED, store.STOPPED):
            # A chain that already ended keeps its outcome. Rewriting it to "stopped
            # by the phone" would erase the only copy of why it failed.
            return record
        record["pauseRequested"] = False
        record["state"] = store.STOPPED
        record["error"] = "stopped by the phone"
        for seg in record["segs"]:
            if seg.get("state") in ("pending", "running", "extracting"):
                seg["state"] = "stopped"
        prompt_id = self._current_prompt(record)
        if prompt_id and cancel_current:
            self._cancel(prompt_id)
        return self._save(record)

    def _current_prompt(self, record: dict) -> str | None:
        index = record.get("currentSegment") or 1
        for seg in record.get("segs") or []:
            if seg.get("index") == index:
                return seg.get("promptId")
        return None

    def _cancel(self, prompt_id: str) -> None:
        try:
            queue = _queue()
            if hasattr(queue, "interrupt_if_running"):
                queue.interrupt_if_running(prompt_id)
            queue.delete_queue_item(lambda item: item[1] == prompt_id)
        except Exception:
            pass

    # -- the loop ----------------------------------------------------------
    async def _loop(self) -> None:
        while True:
            try:
                await self._step()
            except Exception:
                import logging

                logging.getLogger("h3relay").exception("relay loop error")
            await asyncio.sleep(POLL_SECONDS)

    async def _step(self) -> None:
        if self.active:
            return
        candidate = next(
            (item for item in self.ordered() if item["state"] in (store.QUEUED, store.RUNNING)),
            None,
        )
        if candidate is None:
            return
        self.active = candidate["chainId"]
        candidate["state"] = store.RUNNING
        self._save(candidate)
        try:
            await self._run(candidate)
        finally:
            self.active = None

    async def _run(self, record: dict) -> None:
        while True:
            if record["state"] == store.STOPPED:
                return
            if record["state"] == store.PAUSED:
                return
            index = record.get("currentSegment") or 1
            if index > record["segments"]:
                record["state"] = store.DONE
                record["currentSegment"] = record["segments"]
                self._save(record)
                return

            seg = record["segs"][index - 1]
            if seg.get("state") == "done":
                record["currentSegment"] = index + 1
                self._save(record)
                continue

            try:
                if not seg.get("promptId"):
                    prompt = self._graph_for(record, index)
                    seg["promptId"] = await submit(prompt)
                    seg["state"] = "running"
                    seg["startedAt"] = int(time.time() * 1000)
                    self._save(record)
            except graph.PlanError as error:
                self._fail(record, seg, "plan: %s" % error)
                return
            except SubmitError as error:
                self._fail(record, seg, "rejected: %s" % error)
                return
            except Exception as error:
                # Anything unexpected while handing the graph over must stop the chain
                # with a reason. Retrying silently leaves the panel showing "生成中"
                # forever, which is worse than stopping.
                self._fail(record, seg, "submit: %s: %s" % (type(error).__name__, error))
                return

            outcome = await self._wait(record, seg)
            if outcome is None:
                return  # stopped while waiting
            if outcome == "lost":
                # The graph never appeared and is not running: resubmitting this
                # segment is safe, because it starts from the previous segment's
                # tail, which is already on disk.
                seg["promptId"] = None
                seg["note"] = "resubmitted after the server lost it"
                self._save(record)
                continue
            if outcome == "error":
                self._fail(record, seg, self._error_text(seg))
                return
            if outcome == "timeout":
                # Nothing is coming. Interrupt the prompt instead of leaving the card
                # generating a segment nobody will collect, and say how long it waited.
                self._cancel(seg["promptId"])
                minutes = max(1, int(_timeout_seconds(record) / 60))
                self._fail(record, seg, "the segment did not finish within %d minutes; it was cancelled" % minutes)
                return

            try:
                self._finish_segment(record, seg, index)
            except frame.FrameError as error:
                self._fail(record, seg, "tail frame: %s" % error)
                return
            record["currentSegment"] = index + 1
            if record.get("pauseRequested"):
                record["pauseRequested"] = False
                record["state"] = store.PAUSED
                self._save(record)
                return
            self._save(record)

    def _graph_for(self, record: dict, index: int) -> dict:
        plan = record.get("plan") or []
        step = plan[index - 1] if len(plan) >= index else {}

        # A caller that brought its own workflow already decided the model, the LoRA
        # stack and every advanced scalar. Rebuilding from the bundled template would
        # silently swap all three, so its graph runs as given and only the tail is ours.
        brought = step.get("graph")
        if isinstance(brought, dict) and brought:
            if index == 1:
                return copy.deepcopy(brought)
            tail = record.get("tail")
            if not tail:
                raise graph.PlanError("the previous segment produced no tail frame")
            return graph.inject_tail(brought, tail)

        start = step.get("startImage") if index == 1 else record.get("tail")
        if index > 1 and not start:
            raise graph.PlanError("the previous segment produced no tail frame")
        # Each segment keeps its own wording, size, steps, seed and pictures; the tail
        # is appended after that segment's own references, never in place of one.
        return graph.build(
            record["templateId"],
            step.get("prompt") or "",
            step.get("params") or {},
            step.get("seed"),
            graph.segment_prefix(record.get("numbering") or {}, index),
            start,
            step.get("references") or [],
            index,
        )

    async def _wait(self, record: dict, seg: dict) -> str | None:
        prompt_id = seg["promptId"]
        timeout = _timeout_seconds(record)
        began = time.monotonic()
        missing_since = None
        while True:
            if record["state"] == store.STOPPED:
                return None
            entry = _history(prompt_id)
            if entry is not None:
                return "success" if _status(entry) == "success" else "error"
            if _live(prompt_id):
                missing_since = None
            else:
                missing_since = missing_since or time.monotonic()
                if time.monotonic() - missing_since > LOST_GRACE_SECONDS:
                    return "lost"
            if time.monotonic() - began > timeout:
                return "timeout"
            await asyncio.sleep(POLL_SECONDS)

    def _error_text(self, seg: dict) -> str:
        entry = _history(seg.get("promptId") or "")
        if not entry:
            return "the segment did not finish in time"
        status = entry.get("status") or {}
        for message in status.get("messages") or []:
            if isinstance(message, list) and len(message) > 1 and message[0] == "execution_error":
                detail = message[1] or {}
                node = detail.get("node_type") or detail.get("node_id") or "?"
                text = detail.get("exception_message") or "execution error"
                return "%s: %s" % (node, str(text).strip()[:300])
        return "the segment failed"

    def _finish_segment(self, record: dict, seg: dict, index: int) -> None:
        entry = _history(seg.get("promptId") or "") or {}
        video = _video_of(entry)
        if video is None:
            raise frame.FrameError("the segment finished but produced no video")
        absolute = _absolute(video)
        seg["video"] = os.path.join(video.get("subfolder") or "", video["filename"]).replace("\\", "/")
        seg["state"] = "done"
        seg["finishedAt"] = int(time.time() * 1000)
        if index < record["segments"]:
            name = "h3_tail_%s_%02d.png" % (record["chainId"], index)
            target = os.path.join(config.input_dir(), name)
            seg["tail"] = frame.extract_tail(absolute, target)
            record["tail"] = name

    def _fail(self, record: dict, seg: dict, message: str) -> None:
        seg["state"] = "failed"
        seg["note"] = message
        seg["finishedAt"] = int(time.time() * 1000)
        record["state"] = store.FAILED
        record["error"] = "segment %d: %s" % (seg["index"], message)
        self._save(record)

    # -- reads -------------------------------------------------------------
    def results(self, chain_id: str) -> dict | None:
        record = self.get(chain_id)
        if not record:
            return None
        files = []
        for seg in record["segs"]:
            if seg.get("video"):
                path = os.path.join(config.output_dir(), seg["video"])
                size = os.path.getsize(path) if os.path.exists(path) else 0
                files.append({"index": seg["index"], "kind": "video", "path": seg["video"], "bytes": size})
            tail = seg.get("tail")
            if isinstance(tail, dict) and tail.get("path"):
                # The tail lives in the input folder, not beside the videos. Report its
                # real size: a phone showing 0 bytes cannot tell a written frame from
                # one that went missing.
                name = os.path.basename(tail["path"])
                path = os.path.join(config.input_dir(), name)
                size = os.path.getsize(path) if os.path.exists(path) else 0
                files.append({"index": seg["index"], "kind": "tail",
                              "path": name, "bytes": size})
        return {"chainId": chain_id, "files": files, "claimed": bool(record.get("claimed"))}

    def claim(self, chain_id: str) -> dict | None:
        record = self.get(chain_id)
        if not record:
            return record
        record["claimed"] = True
        record["claimedAt"] = int(time.time() * 1000)
        return self._save(record)


RUNNER = Runner()
