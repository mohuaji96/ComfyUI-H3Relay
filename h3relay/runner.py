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
import shutil
import time
import uuid

from . import config, frame, graph, store, templates

POLL_SECONDS = 2.0
LOST_GRACE_SECONDS = 20.0
DEFAULT_SEGMENT_TIMEOUT = 3600.0
# How long the queue may stay unreadable before a segment counts as lost. Answering
# "still running" to a broken queue made the loop wait out the whole segment timeout
# with nothing on the card.
UNREADABLE_GRACE_SECONDS = 90.0
# Resubmitting the same segment twice is a sign that something is wrong with this
# server, not with the segment: stop and say so instead of burning the card.
MAX_RESUBMITS = 2
# A segment needs room for a video plus the tail it will cut out of it.
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024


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


def _live(prompt_id: str) -> bool | None:
    """Still queued or currently running; None when the queue cannot be read.

    The three answers are not the same thing. Answering "yes" to a broken queue left
    the loop waiting out an hour of nothing; answering "no" would resubmit a segment
    that is still on the card. Unknown has to stay unknown.
    """
    try:
        running, queued = _queue().get_current_queue_volatile()
    except Exception:
        return None
    for item in list(running) + list(queued):
        try:
            if item[1] == prompt_id:
                return True
        except (TypeError, IndexError):
            continue
    return False


def _free_bytes() -> int:
    try:
        return shutil.disk_usage(config.output_dir()).free
    except Exception:
        return -1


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


async def submit(prompt: dict, prompt_id: str | None = None) -> str:
    """Hand one segment to ComfyUI's own queue, exactly as its /prompt route does.

    The id can be decided by the caller so it can be written down *before* the queue
    sees the graph: a crash between the two then leaves a record that can be checked
    against the queue instead of a segment nobody can account for.
    """
    import execution  # type: ignore

    server = _server()
    prompt_id = prompt_id or str(uuid.uuid4())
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
        self._resumed = False

    # -- bookkeeping -------------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return
        for record in store.all_records():
            self.records[record["chainId"]] = record
        self._loaded = True

    def resume_all(self) -> None:
        """Picks up the chains that were unfinished when this process last stopped.

        Nothing was running on the GPU while the process was down, so a chain recorded
        as running goes back to queued and the segment that was in flight keeps its
        prompt id: the loop then waits on the real prompt if it is still in ComfyUI's
        queue, and resubmits it otherwise. Without this the chain stayed "running"
        forever with nobody driving it.
        """
        import logging

        self.load()
        recovered = []
        for record in self.records.values():
            if record.get("state") not in (store.RUNNING, store.QUEUED):
                continue
            record["state"] = store.QUEUED
            for seg in record.get("segs") or []:
                if seg.get("state") in ("running", "extracting", "submitting"):
                    seg["state"] = "queued"
            self._save(record)
            recovered.append(record["chainId"])
        if recovered:
            logging.getLogger("h3relay").info("resuming %d chain(s): %s",
                                              len(recovered), ", ".join(recovered))
            self.ensure_started()

    def resume_once(self) -> None:
        """Picks unfinished chains up the first time anyone is listening.

        [resume_all] has to run inside a loop; routes are registered before ComfyUI's
        loop exists, so the first request is the other place it can happen.
        """
        if self._resumed:
            return
        self._resumed = True
        self.resume_all()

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
        """Stores the chain, on disk first and in memory only once the write landed.

        The other order leaves a chain the loop will happily run while no copy of it
        exists on disk: after a restart it is gone, and the phone is polling an id
        that no longer answers.
        """
        self.load()
        store.save(record)
        self.records[record["chainId"]] = record
        return record

    def _save(self, record: dict) -> dict:
        """Writes the record. A disk that refuses the write must not kill the chain.

        The copy in memory is still the best record this process has, so the run keeps
        going; the failure is logged because a restart would then lose that progress.
        """
        try:
            return store.save(record)
        except Exception:
            import logging

            logging.getLogger("h3relay").exception("could not save chain %s",
                                                   record.get("chainId"))
            return record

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
        """Stops the chain. Two shapes, because stopping is two different things.

        Soft (the default): the segment already on the GPU is allowed to finish and is
        kept, and only the ones after it are dropped. Throwing away several minutes of
        generation to save a few seconds is the wrong trade for a button the phone
        offers as "stop when this one is done".

        Hard (`cancelCurrent`): interrupt the prompt now and discard it.
        """
        record = self.get(chain_id)
        if not record:
            return None
        if record["state"] in (store.DONE, store.FAILED, store.STOPPED):
            # A chain that already ended keeps its outcome. Rewriting it to "stopped
            # by the phone" would erase the only copy of why it failed.
            return record
        record["pauseRequested"] = False
        prompt_id = self._current_prompt(record)
        busy = bool(prompt_id) and self._generating(record)
        if busy and not cancel_current:
            record["stopRequested"] = True
            return self._save(record)
        record["stopRequested"] = False
        record["state"] = store.STOPPED
        record["error"] = "stopped by the phone"
        for seg in record["segs"]:
            if seg.get("state") in ("pending", "running", "extracting", "submitting", "queued"):
                seg["state"] = "stopped"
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
            if record.get("stopRequested"):
                # Asked to stop while nothing was on the card: nothing more goes out.
                self._settle_stop(record)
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

            if not self._has_room(record, seg):
                return

            try:
                if not seg.get("promptId"):
                    prompt = self._graph_for(record, index)
                    prompt_id = str(uuid.uuid4())
                    # Written down before the queue can see the graph. If this process
                    # dies in between, the next start finds an id it can look up
                    # instead of a segment that may or may not be running.
                    seg["promptId"] = prompt_id
                    seg["state"] = "submitting"
                    self._save(record)
                    seg["promptId"] = await submit(prompt, prompt_id)
                    seg["state"] = "running"
                    seg["startedAt"] = int(time.time() * 1000)
                    seg["lostCount"] = 0
                    self._save(record)
                elif seg.get("state") != "running":
                    # Resumed from disk: the prompt may still be in the queue, so the
                    # row has to look like it is being waited on.
                    seg["state"] = "running"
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
                # tail, which is already on disk. Twice is enough — past that the
                # queue itself is the problem and repeating it only burns the card.
                seg["lostCount"] = int(seg.get("lostCount") or 0) + 1
                if seg["lostCount"] > MAX_RESUBMITS:
                    self._fail(record, seg,
                               "the server lost this segment %d times in a row" % seg["lostCount"])
                    return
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
                await self._finish_segment(record, seg, index)
            except frame.FrameError as error:
                self._fail(record, seg, "tail frame: %s" % error)
                return
            # The last segment finishing is the end of the chain. Checking the pause
            # request first left a chain that could never reach "done" as long as one
            # had been asked for while it was running.
            if index >= record["segments"]:
                record["currentSegment"] = record["segments"]
                record["state"] = store.DONE
                record["stopRequested"] = False
                self._save(record)
                return
            record["currentSegment"] = index + 1
            if record.get("stopRequested"):
                self._settle_stop(record)
                return
            if record.get("pauseRequested"):
                record["pauseRequested"] = False
                record["state"] = store.PAUSED
                self._save(record)
                return
            self._save(record)

    def _has_room(self, record: dict, seg: dict) -> bool:
        """True when the output disk can take another segment."""
        free = _free_bytes()
        if free < 0 or free >= MIN_FREE_BYTES:
            return True
        self._fail(record, seg, "only %d MB left on the output disk; the segment was not started"
                   % max(0, free // (1024 * 1024)))
        return False

    def _settle_stop(self, record: dict) -> None:
        """Turns a soft stop into a stopped chain, keeping what already finished."""
        record["stopRequested"] = False
        record["state"] = store.STOPPED
        record["error"] = "stopped by the phone"
        for seg in record["segs"]:
            if seg.get("state") in ("pending", "running", "extracting", "submitting", "queued"):
                seg["state"] = "stopped"
        self._save(record)

    def _graph_for(self, record: dict, index: int) -> dict:
        plan = record.get("plan") or []
        step = plan[index - 1] if len(plan) >= index else {}

        # A caller that brought its own workflow already decided the model, the LoRA
        # stack and every advanced scalar. Rebuilding from the bundled template would
        # silently swap all three, so its graph runs as given and only the tail is ours.
        brought = step.get("graph")
        if isinstance(brought, dict) and brought:
            # The files are still named by the chain, not by whatever prefix happened to
            # be in the caller's graph: the record and the folder have to agree.
            prefix = graph.segment_prefix(record.get("numbering") or {}, index)
            if index == 1:
                return graph.apply_prefix(brought, prefix)
            tail = record.get("tail")
            if not tail:
                raise graph.PlanError("the previous segment produced no tail frame")
            return graph.inject_tail(graph.apply_prefix(brought, prefix), tail)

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
        unreadable_since = None
        while True:
            if record["state"] == store.STOPPED:
                return None
            entry = _history(prompt_id)
            if entry is not None:
                return "success" if _status(entry) == "success" else "error"
            live = _live(prompt_id)
            if live is None:
                # The queue cannot be read at all. That is neither "running" nor
                # "lost": hold the missing timer, and give up only after a while.
                missing_since = None
                unreadable_since = unreadable_since or time.monotonic()
                if time.monotonic() - unreadable_since > UNREADABLE_GRACE_SECONDS:
                    return "lost"
            elif live:
                missing_since = None
                unreadable_since = None
            else:
                unreadable_since = None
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

    async def _finish_segment(self, record: dict, seg: dict, index: int) -> None:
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
            # Cutting the tail shells out to ffmpeg and can take minutes on a long
            # clip. Run off the event loop: this thread also serves every HTTP route,
            # and the phone polls it every two seconds.
            seg["state"] = "extracting"
            self._save(record)
            seg["tail"] = await asyncio.to_thread(frame.extract_tail, absolute, target)
            seg["state"] = "done"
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
