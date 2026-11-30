"""The chain engine.

One queue, first come first served, one chain at a time. Inside a chain the
segments are strictly sequential — the next one cannot start until the previous
one produced the frame it begins from. Ordinary jobs the user sends meanwhile are
not touched: this process submits one segment, waits, and submits the next, so
anything else simply lands between two segments.

A segment that fails stops the chain; everything already generated is kept.

Two rules run through everything below:

* Never guess. History and queue each answer in three ways — found / absent /
  unreadable — and only a *confident* absence allows a resubmit or a "lost"
  verdict. An unreadable queue is neither.
* Never claim a fact that was not written down. The intent to submit is on disk
  before the queue sees the graph, and a write that fails stops the chain in
  protection mode instead of letting it run unrecorded.
"""

import asyncio
import json
import os
import shutil
import time
import uuid

from . import config, frame, graph, store, templates

POLL_SECONDS = 2.0
LOST_GRACE_SECONDS = 20.0
DEFAULT_SEGMENT_TIMEOUT = 3600.0
MIN_SEGMENT_TIMEOUT = 30.0
MAX_SEGMENT_TIMEOUT = 24 * 3600.0
# How long the queue may stay unreadable before a segment counts as lost. Answering
# "still running" to a broken queue made the loop wait out the whole segment timeout
# with nothing on the card.
UNREADABLE_GRACE_SECONDS = 90.0
# Resubmitting the same segment twice is a sign that something is wrong with this
# server, not with the segment: stop and say so instead of burning the card.
MAX_RESUBMITS = 2
# A segment needs room for a video plus the tail it will cut out of it.
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024

# Segment states. `submitting` exists so a crash between "the id is on disk" and "the
# queue answered" leaves a row that says exactly that, instead of a row that claims
# the segment is running when it may never have been handed over.
SEG_PENDING = "pending"
SEG_SUBMITTING = "submitting"
SEG_QUEUED = "queued"
SEG_RUNNING = "running"
SEG_EXTRACTING = "extracting"
SEG_DONE = "done"
SEG_FAILED = "failed"
SEG_STOPPED = "stopped"
# Neither failed nor finished: the queue never answered, so the segment may have run.
SEG_UNKNOWN = "unknown"
SEG_IN_FLIGHT = (SEG_SUBMITTING, SEG_QUEUED, SEG_RUNNING, SEG_EXTRACTING)

# History / queue answers. `unknown` is a real answer and must never be folded into
# either of the others.
FOUND = "found"
ABSENT = "absent"
UNKNOWN = "unknown"
PRESENT = "present"


class StorageUnavailable(RuntimeError):
    """The record could not be written; the chain must not run unrecorded."""


class SubmitError(RuntimeError):
    pass


def _timeout_seconds(record: dict) -> float:
    """A finite, positive, bounded timeout — even when `policy` was hand-edited.

    1.2.0 read the value straight off the record and passed it to `float()`. A policy
    written as a list, or a string, raised outside the loop's own try block and left the
    chain "running" forever, logging the same traceback every two seconds.
    """
    policy = record.get("policy")
    value = policy.get("segmentTimeoutSec") if isinstance(policy, dict) else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DEFAULT_SEGMENT_TIMEOUT
    if number != number or number in (float("inf"), float("-inf")) or number <= 0:
        return DEFAULT_SEGMENT_TIMEOUT
    return max(MIN_SEGMENT_TIMEOUT, min(MAX_SEGMENT_TIMEOUT, number))


def _queue():
    from server import PromptServer  # type: ignore

    return PromptServer.instance.prompt_queue


def _server():
    from server import PromptServer  # type: ignore

    return PromptServer.instance


def _history(prompt_id: str) -> tuple[str, dict | None]:
    """(FOUND|ABSENT|UNKNOWN, entry). A broken history is not an absent prompt."""
    if not prompt_id:
        return ABSENT, None
    try:
        entry = _queue().get_history(prompt_id=prompt_id).get(prompt_id)
    except Exception:
        return UNKNOWN, None
    if entry is None:
        return ABSENT, None
    return FOUND, entry


def _live(prompt_id: str) -> str:
    """PRESENT / ABSENT / UNKNOWN — still queued or currently running, or was not.

    The three answers are not the same thing. Answering "yes" to a broken queue left
    the loop waiting out an hour of nothing; answering "no" would resubmit a segment
    that is still on the card. Unknown has to stay unknown.
    """
    if not prompt_id:
        return ABSENT
    try:
        running, queued = _queue().get_current_queue_volatile()
    except Exception:
        return UNKNOWN
    for item in list(running) + list(queued):
        try:
            if item[1] == prompt_id:
                return PRESENT
        except (TypeError, IndexError):
            continue
    return ABSENT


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


def _folder(name: str) -> str:
    """The ComfyUI folder a file type lives in. Output is the default, not the only one."""
    if name == "temp":
        return os.path.join(os.path.dirname(config.output_dir()), "temp")
    if name == "input":
        return config.input_dir()
    return config.output_dir()


def _absolute(item: dict) -> str:
    return os.path.join(_folder(str(item.get("type") or "output")),
                        item.get("subfolder") or "", item["filename"])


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
        for chain_id, record, problem in store.scan():
            if record:
                self.records[chain_id] = record
            elif problem:
                import logging

                logging.getLogger("h3relay").warning(
                    "chain %s skipped while loading: %s (the file is kept)", chain_id, problem)
        self._loaded = True

    def resume_all(self) -> None:
        """Picks up the chains that were unfinished when this process last stopped.

        Nothing was running on the GPU while the process was down, so a chain recorded
        as running goes back to queued and the segment that was in flight keeps its
        prompt id: the loop then waits on the real prompt if it is still in ComfyUI's
        queue, and resubmits it otherwise. Without this the chain stayed "running"
        forever with nobody driving it.

        A segment that was caught mid-submit is not resubmitted blindly: the id it was
        given stays, and the segment is flagged for reconciliation — [Runner._wait]
        decides from the queue whether that id ever landed.
        """
        import logging

        self.load()
        recovered = []
        for record in self.records.values():
            if record.get("state") not in (store.RUNNING, store.QUEUED):
                continue
            record["state"] = store.QUEUED
            for seg in record.get("segs") or []:
                if seg.get("state") == SEG_SUBMITTING:
                    seg["state"] = SEG_QUEUED
                    seg["needsReconcile"] = True
                elif seg.get("state") in (SEG_RUNNING, SEG_QUEUED, SEG_EXTRACTING):
                    seg["state"] = SEG_QUEUED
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
        """Writes the record but never raises. Only for state a crash can re-derive.

        Progress between two durable points — a pulled progress figure, a note — may be
        lost without anyone being misled. Anything the chain's correctness rests on
        (the intent to submit, a terminal state) goes through [require] instead.
        """
        try:
            return store.save(record)
        except Exception:
            import logging

            logging.getLogger("h3relay").exception("could not save chain %s",
                                                   record.get("chainId"))
            return record

    def require(self, record: dict) -> dict:
        """Writes the record and raises [StorageUnavailable] when it did not land."""
        try:
            return store.save(record)
        except Exception as error:
            raise StorageUnavailable("%s: %s" % (type(error).__name__, error)) from error

    def _protect(self, record: dict, message: str) -> None:
        """Stops the chain in memory because its state can no longer be trusted on disk.

        The record stays in memory so the phone can be told what happened; the next
        successful write is what preserves it. Nothing more is submitted.
        """
        import logging

        logging.getLogger("h3relay").error("chain %s protected: %s", record.get("chainId"), message)
        record["state"] = store.FAILED
        record["error"] = message
        record["errorCode"] = "storage_unavailable"
        record["storageFailed"] = True
        record["needsReview"] = True
        record["stopRequested"] = False
        record["cancelRequested"] = False
        record["pauseRequested"] = False
        for seg in record.get("segs") or []:
            if seg.get("state") in (SEG_PENDING, SEG_SUBMITTING, SEG_QUEUED, SEG_RUNNING,
                                    SEG_EXTRACTING):
                seg["state"] = SEG_FAILED
                seg["note"] = seg.get("note") or message
        self._save(record)

    # -- control -----------------------------------------------------------
    def pause(self, chain_id: str) -> dict | None:
        record = self.get(chain_id)
        if not record or record["state"] in store.TERMINAL:
            return record
        if self._busy(record):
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
        try:
            return self.require(record)
        except StorageUnavailable as error:
            # Same rule as a submit: a chain that cannot be recorded as resumed must not
            # start generating again.
            self._protect(record, "the chain could not be recorded as resumed (%s)" % error)
            return record

    def _busy(self, record: dict) -> bool:
        """A segment is somewhere between "handed over" and "video on disk"."""
        return any(seg.get("state") in SEG_IN_FLIGHT for seg in record.get("segs") or [])

    def stop(self, chain_id: str, cancel_current: bool = False) -> dict | None:
        """Stops the chain. Two shapes, because stopping is two different things.

        Soft (the default): the segment already on the GPU is allowed to finish and is
        kept, and only the ones after it are dropped. Throwing away several minutes of
        generation to save a few seconds is the wrong trade for a button the phone
        offers as "stop when this one is done".

        Hard (`cancelCurrent`): ask ComfyUI to interrupt the prompt now. The chain only
        reports "stopped" once the queue agrees the prompt is gone; until then it
        carries `cancelRequested`, so the phone can show that the interruption is
        still in flight instead of an outcome nobody verified.
        """
        record = self.get(chain_id)
        if not record:
            return None
        if record["state"] in store.TERMINAL:
            # A chain that already ended keeps its outcome. Rewriting it to "stopped
            # by the phone" would erase the only copy of why it failed.
            return record
        record["pauseRequested"] = False
        prompt_id = self._current_prompt(record)
        busy = bool(prompt_id) and self._busy(record)
        if not busy:
            record["stopRequested"] = False
            record["cancelRequested"] = False
            return self._settle_stop(record)
        if not cancel_current:
            record["stopRequested"] = True
            return self._save(record)
        record["stopRequested"] = False
        record["cancelRequested"] = True
        outcome = self._cancel(prompt_id)
        if outcome["confirmed"]:
            record["cancelRequested"] = False
            record["cancelOutcome"] = outcome
            return self._settle_stop(record)
        # Not confirmed: the segment may still be loading or the queue may be
        # unreadable. The loop settles it as soon as the queue says the prompt is gone.
        record["cancelOutcome"] = outcome
        return self._save(record)

    def _current_prompt(self, record: dict) -> str | None:
        index = record.get("currentSegment") or 1
        for seg in record.get("segs") or []:
            if seg.get("index") == index:
                return seg.get("promptId")
        return None

    def _cancel(self, prompt_id: str) -> dict:
        """Asks ComfyUI to drop a prompt and reports whether that can be confirmed."""
        outcome = {"promptId": prompt_id, "interrupted": False, "dequeued": False,
                   "confirmed": False, "unknown": False}
        if not prompt_id:
            outcome["confirmed"] = True
            return outcome
        try:
            queue = _queue()
        except Exception:
            outcome["unknown"] = True
            return outcome
        try:
            if hasattr(queue, "interrupt_if_running"):
                outcome["interrupted"] = bool(queue.interrupt_if_running(prompt_id))
        except Exception:
            outcome["unknown"] = True
        try:
            queue.delete_queue_item(lambda item: item[1] == prompt_id)
            outcome["dequeued"] = True
        except Exception:
            outcome["unknown"] = True
        live = _live(prompt_id)
        if live == ABSENT:
            outcome["confirmed"] = True
        elif live == UNKNOWN:
            outcome["unknown"] = True
        return outcome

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
        self._reconcile_cancels()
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

    def _reconcile_cancels(self) -> None:
        """Settles a hard stop whose prompt was still on the card when it was asked for.

        Only once the queue positively reports the prompt gone; a chain that cannot be
        confirmed keeps `cancelRequested` and stays visibly "stopping".
        """
        for record in self.records.values():
            if not record.get("cancelRequested"):
                continue
            if record["chainId"] == self.active:
                continue  # the running loop settles it in _wait
            prompt_id = self._current_prompt(record)
            live = _live(prompt_id)
            if live == ABSENT:
                record["cancelRequested"] = False
                self._settle_stop(record)
            elif live == PRESENT:
                self._cancel(prompt_id)

    async def _run(self, record: dict) -> None:
        while True:
            if record["state"] in (store.STOPPED, store.FAILED):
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
            if seg.get("state") == SEG_DONE:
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
                    # instead of a segment that may or may not be running. This write
                    # is required: a submit that is not on disk cannot be accounted for
                    # after a restart, so it does not happen at all.
                    seg["promptId"] = prompt_id
                    seg["state"] = SEG_SUBMITTING
                    seg["needsReconcile"] = False
                    try:
                        self.require(record)
                    except StorageUnavailable as error:
                        self._protect(record, "the segment could not be recorded before "
                                              "submission, so nothing was sent (%s)" % error)
                        return
                    handed = await submit(prompt, prompt_id)
                    if not self._adopt(record, seg, handed):
                        return
                elif seg.get("state") != SEG_RUNNING:
                    # Resumed from disk: the prompt may still be in the queue, so the
                    # row has to look like it is being waited on.
                    seg["state"] = SEG_RUNNING
                    self._save(record)
            except graph.PlanError as error:
                self._fail(record, seg, "plan: %s" % error)
                return
            except SubmitError as error:
                seg["promptId"] = None
                seg["state"] = SEG_PENDING
                self._fail(record, seg, "rejected: %s" % error)
                return
            except Exception as error:
                # Anything unexpected while handing the graph over must stop the chain
                # with a reason. Retrying silently leaves the panel showing "生成中"
                # forever, which is worse than stopping.
                seg["promptId"] = None
                seg["state"] = SEG_PENDING
                self._fail(record, seg, "submit: %s: %s" % (type(error).__name__, error))
                return

            outcome = await self._wait(record, seg)
            if outcome is None:
                return  # stopped while waiting
            if outcome == "cancelled":
                record["cancelRequested"] = False
                self._settle_stop(record, "stopped by the phone")
                return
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
                seg["state"] = SEG_PENDING
                seg["note"] = "resubmitted after the server lost it"
                self._save(record)
                continue
            if outcome == "unreadable":
                # The queue never answered. The segment may well have run, so nobody
                # may call it failed *or* resubmit it: hand it to a person.
                self._review(record, seg,
                             "the server's queue could not be read for %d s; the segment's "
                             "outcome is unknown and was not resubmitted"
                             % int(UNREADABLE_GRACE_SECONDS))
                return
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
                self._fail(record, seg, "tail frame: %s [%s]" % (error, getattr(error, "code", "frame_error")))
                return
            except StorageUnavailable as error:
                self._protect(record, "the segment finished but its result could not be "
                                      "recorded (%s)" % error)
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

    def _adopt(self, record: dict, seg: dict, prompt_id: str) -> bool:
        """Takes ownership of a freshly queued prompt. False when the chain gave up first.

        A stop can land while the graph is being validated and queued — that window is
        seconds long and used to be ignored, so a cancelled chain came back to life with
        a segment "running" nobody had asked for.
        """
        seg["promptId"] = prompt_id
        if record["state"] in (store.STOPPED, store.FAILED) or seg.get("state") == SEG_STOPPED:
            self._cancel(prompt_id)
            seg["state"] = SEG_STOPPED
            self._save(record)
            return False
        seg["state"] = SEG_RUNNING
        seg["startedAt"] = int(time.time() * 1000)
        seg["lostCount"] = 0
        seg["needsReconcile"] = False
        try:
            self.require(record)
        except StorageUnavailable as error:
            # The prompt is on the card and the record is not. Stop driving it, keep the
            # id in memory for reconciliation, and say so.
            self._cancel(prompt_id)
            self._protect(record, "the segment was queued but its state could not be saved "
                                  "(%s); the prompt was cancelled" % error)
            return False
        return True

    def _has_room(self, record: dict, seg: dict) -> bool:
        """True when the output disk can take another segment."""
        free = _free_bytes()
        if free < 0 or free >= MIN_FREE_BYTES:
            return True
        self._fail(record, seg, "only %d MB left on the output disk; the segment was not started"
                   % max(0, free // (1024 * 1024)))
        return False

    def _settle_stop(self, record: dict, reason: str = "stopped by the phone") -> dict:
        """Turns a stop into a stopped chain, keeping what already finished."""
        import logging

        logging.getLogger("h3relay").info("chain %s stopped after segment %s: %s",
                                          record.get("chainId"), record.get("currentSegment"),
                                          reason)
        record["stopRequested"] = False
        record["cancelRequested"] = False
        record["pauseRequested"] = False
        record["state"] = store.STOPPED
        record["error"] = reason
        for seg in record.get("segs") or []:
            if seg.get("state") in (SEG_PENDING, SEG_SUBMITTING, SEG_QUEUED, SEG_RUNNING,
                                    SEG_EXTRACTING):
                seg["state"] = SEG_STOPPED
        return self._save(record)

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
        """What happened to the segment. Only a confident absence counts as lost."""
        prompt_id = seg["promptId"]
        timeout = _timeout_seconds(record)
        began = time.monotonic()
        missing_since = None
        unreadable_since = None
        while True:
            if record["state"] == store.STOPPED:
                return None
            if record.get("cancelRequested"):
                live = _live(prompt_id)
                if live == ABSENT:
                    return "cancelled"
                if live == UNKNOWN:
                    # Ask again; the queue may be restarting. Only give up after the
                    # same grace any other unreadable window gets.
                    unreadable_since = unreadable_since or time.monotonic()
                    if time.monotonic() - unreadable_since > UNREADABLE_GRACE_SECONDS:
                        return "cancelled"
                else:
                    unreadable_since = None
                if time.monotonic() - began > timeout:
                    # The interruption was asked for long ago and the prompt is still on
                    # the card. Say so rather than looping forever.
                    record["cancelOutcome"] = {"promptId": prompt_id, "confirmed": False,
                                               "unknown": True}
                    return "cancelled"
                await asyncio.sleep(POLL_SECONDS)
                continue

            state, entry = _history(prompt_id)
            if state == FOUND:
                return "success" if _status(entry) == "success" else "error"
            live = _live(prompt_id)
            if state == UNKNOWN or live == UNKNOWN:
                # Neither "running" nor "lost": hold the missing timer, and give up only
                # after a while — and then as "unknown", never as "lost".
                missing_since = None
                unreadable_since = unreadable_since or time.monotonic()
                if time.monotonic() - unreadable_since > UNREADABLE_GRACE_SECONDS:
                    return "unreadable"
            elif live == PRESENT:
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
        state, entry = _history(seg.get("promptId") or "")
        if state != FOUND or not entry:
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
        entry_state, entry = _history(seg.get("promptId") or "")
        entry = entry or {}
        video = _video_of(entry)
        if video is None:
            raise frame.FrameError("the segment finished but produced no video", "no_video")
        absolute = _absolute(video)
        seg["video"] = os.path.join(video.get("subfolder") or "", video["filename"]).replace("\\", "/")
        # The type decides where the file lives. 1.2.0 kept only the relative name and
        # then always looked in output/, so a temp file read as missing forever.
        seg["videoType"] = str(video.get("type") or "output")
        seg["videoSubfolder"] = video.get("subfolder") or ""
        seg["videoName"] = video["filename"]
        seg["finishedAt"] = int(time.time() * 1000)
        if index < record["segments"]:
            name = "h3_tail_%s_%02d.png" % (record["chainId"], index)
            target = os.path.join(config.input_dir(), name)
            # Cutting the tail shells out to ffmpeg and can take minutes on a long
            # clip. Run off the event loop: this thread also serves every HTTP route,
            # and the phone polls it every two seconds.
            seg["state"] = SEG_EXTRACTING
            self._save(record)
            try:
                seg["tail"] = await asyncio.to_thread(frame.extract_tail, absolute, target)
            except frame.FrameError as error:
                # The video is already on disk and its path is already in the record, so
                # a later version can re-cut only the tail instead of regenerating the
                # segment. Nothing is guessed here: the chain stops and says which code.
                seg["tailError"] = getattr(error, "code", "frame_error")
                seg["tailSource"] = absolute
                raise
            record["tail"] = name
        seg["state"] = SEG_DONE
        seg.pop("needsReconcile", None)
        # The video and the tail are on disk; if this write fails nobody can tell what
        # the segment produced after a restart, so it is required.
        self.require(record)

    def _fail(self, record: dict, seg: dict, message: str) -> None:
        import logging

        logging.getLogger("h3relay").warning("chain %s: segment %d failed: %s",
                                             record.get("chainId"), seg.get("index"), message)
        seg["state"] = SEG_FAILED
        seg["note"] = message
        seg["finishedAt"] = int(time.time() * 1000)
        record["state"] = store.FAILED
        record["error"] = "segment %d: %s" % (seg["index"], message)
        record["stopRequested"] = False
        record["cancelRequested"] = False
        self._save(record)

    def _review(self, record: dict, seg: dict, message: str) -> None:
        """A segment whose outcome could not be established: nobody may guess it."""
        import logging

        logging.getLogger("h3relay").warning("chain %s needs review: %s",
                                             record.get("chainId"), message)
        seg["state"] = SEG_UNKNOWN
        seg["note"] = message
        record["needsReview"] = True
        record["state"] = store.FAILED
        record["error"] = "segment %d: %s" % (seg["index"], message)
        self._save(record)

    # -- reads -------------------------------------------------------------
    def _file(self, index: int, kind: str, item: dict) -> dict:
        """One result row, with the type kept so the phone can find the file again."""
        name = str(item.get("filename") or "")
        subfolder = item.get("subfolder") or ""
        folder_type = str(item.get("type") or "output")
        path = os.path.join(_folder(folder_type), subfolder, name)
        try:
            size = os.path.getsize(path)
            known = True
        except OSError:
            size = None
            known = False
        row = {
            "index": index,
            "kind": kind,
            "path": os.path.join(subfolder, name).replace("\\", "/"),
            "subfolder": subfolder,
            "filename": name,
            "type": folder_type,
            "bytes": size,
            # False when the file cannot be measured: a phone showing 0 bytes cannot
            # tell a written frame from one that went missing, so it is not told 0.
            "sizeKnown": known,
        }
        return row

    def results(self, chain_id: str) -> dict | None:
        record = self.get(chain_id)
        if not record:
            return None
        files = []
        for seg in record["segs"]:
            video = seg.get("video")
            if video:
                files.append(self._file(seg["index"], "video", {
                    "filename": seg.get("videoName") or os.path.basename(video),
                    "subfolder": seg.get("videoSubfolder") or os.path.dirname(video),
                    "type": seg.get("videoType") or "output",
                }))
            tail = seg.get("tail")
            if isinstance(tail, dict) and tail.get("path"):
                # The tail lives in the input folder, not beside the videos.
                name = os.path.basename(tail["path"])
                files.append(self._file(seg["index"], "tail", {
                    "filename": name, "subfolder": "", "type": "input",
                }))
        return {"chainId": chain_id, "files": files, "claimed": bool(record.get("claimed"))}

    def claim(self, chain_id: str) -> dict | None:
        record = self.get(chain_id)
        if not record:
            return record
        record["claimed"] = True
        record["claimedAt"] = int(time.time() * 1000)
        return self._save(record)

    # -- removal -----------------------------------------------------------
    def forget(self, chain_id: str, delete_outputs: bool = False) -> dict:
        """Deletes one record the user asked to delete; never anything else by accident.

        Refused while the chain is running or still in ComfyUI's queue: the file is the
        only place that says what is on the card. Videos and tails are kept unless the
        caller explicitly asked for them, and only files that resolve inside ComfyUI's
        own output folder are ever removed.
        """
        record = self.get(chain_id)
        if not record:
            return {"removed": False, "reason": "unknown_chain"}
        if record["state"] in (store.RUNNING, store.QUEUED) or self._busy(record):
            return {"removed": False, "reason": "still_running"}
        removed = []
        skipped = []
        if delete_outputs:
            root = os.path.realpath(config.output_dir())
            for seg in record.get("segs") or []:
                for name in (seg.get("video"),):
                    if not name:
                        continue
                    target = os.path.realpath(os.path.join(root, name))
                    if not target.startswith(root + os.sep) or not os.path.isfile(target):
                        skipped.append(name)
                        continue
                    try:
                        os.remove(target)
                        removed.append(name)
                    except OSError:
                        skipped.append(name)
        try:
            store.delete(chain_id)
        except OSError as error:
            return {"removed": False, "reason": "could_not_delete", "message": str(error)}
        self.records.pop(chain_id, None)
        return {"removed": True, "files": removed, "skipped": skipped}


RUNNER = Runner()
