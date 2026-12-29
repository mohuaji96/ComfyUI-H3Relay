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
import random
import shutil
import time
import uuid

from . import (config, events, frame, graph, history, integrity, scheduler, store,
               stream, templates)
from . import tail as tails

POLL_SECONDS = 2.0
LOST_GRACE_SECONDS = 20.0
# How long one segment may spend *generating*. Queueing is not generating: a segment
# that sat an hour behind someone else's job and then rendered for three minutes did
# nothing wrong, and 1.3.7 charged those three minutes plus the hour against this.
DEFAULT_SEGMENT_TIMEOUT = 3600.0
MIN_SEGMENT_TIMEOUT = 30.0
MAX_SEGMENT_TIMEOUT = 24 * 3600.0
# The separate backstop for the wait before the card is free. Far longer than the
# generation timeout because waiting costs nothing, and a chain that gave up while it
# was still fourth in line would be worse than one that waited. 0 means no limit.
DEFAULT_QUEUE_TIMEOUT = 86400.0
MAX_QUEUE_TIMEOUT = 7 * 24 * 3600.0
# How long the queue may stay unreadable before a segment counts as lost. Answering
# "still running" to a broken queue made the loop wait out the whole segment timeout
# with nothing on the card.
UNREADABLE_GRACE_SECONDS = 90.0
# Resubmitting the same segment twice is a sign that something is wrong with this
# server, not with the segment: stop and say so instead of burning the card.
MAX_RESUBMITS = 2
# How many times one segment may be handed to the queue again because a restart wiped
# ComfyUI's in-memory history. One is enough: the prompt was acknowledged, so its
# disappearance can only be that restart, and a second attempt means it vanished again
# for a reason nobody has explained yet.
MAX_RESTART_RESUBMITS = 1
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

# How a re-run is scoped. "target_only" re-renders the segment the user pointed at and
# marks what follows as stale; "target_and_following" re-renders everything from there.
RETRY_MODES = ("target_only", "target_and_following")

# Seeds stay under the smallest cap found in a graph that reads one: Easy-Use's easy
# seed node refuses anything above 2^50 and drops the whole output with it. Rolling a
# re-run inside the same range is what keeps a retried segment from being refused for
# a reason that has nothing to do with the user's request.
SEED_MAX = 1_125_899_906_842_624

# Who a chain's per-prompt events are addressed to when the phone did not say.
# ComfyUI routes `execution_start`, `executing`, `progress`, `executed`,
# `execution_error` and the preview node's frames to the socket named by
# `extra_data["client_id"]` and drops them when no socket carries that id
# (`server.send_json`: `elif sid in self.sockets`). A hard-coded id with no socket
# behind it is why a chain ran for sixteen minutes with nothing on the phone.
RELAY_FALLBACK_CLIENT = "h3relay"

# History / queue answers. `unknown` is a real answer and must never be folded into
# either of the others.
FOUND = "found"
ABSENT = "absent"
UNKNOWN = "unknown"
PRESENT = "present"
# Where a prompt is, when it is still somewhere: on the card, or in line for it.
SPOT_RUNNING = "on_card"
SPOT_QUEUED = "in_line"


class StorageUnavailable(RuntimeError):
    """The record could not be written; the chain must not run unrecorded."""


class RecordGone(RuntimeError):
    """The chain was deleted while work on it was still running elsewhere.

    A verification or a tail copy can take seconds, and the user can delete the chain in
    the middle of it. Saving the answer then writes a record nobody asked for, holding a
    file this delete either removed or refused to remove — the chain comes back from the
    dead and the phone lists a video that will not play.
    """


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


def _queue_timeout_seconds(record: dict) -> float | None:
    """How long a segment may stay queued. None is the "no limit" setting.

    Kept apart from [_timeout_seconds] on purpose: one is a promise about the card,
    the other about the queue, and folding them together is exactly the bug this
    replaces. An unreadable value falls back to the default rather than to no limit,
    so a hand-edited policy cannot leave a chain waiting forever by accident.
    """
    policy = record.get("policy")
    value = policy.get("queueTimeoutSec") if isinstance(policy, dict) else None
    if value is None:
        return DEFAULT_QUEUE_TIMEOUT
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DEFAULT_QUEUE_TIMEOUT
    if number != number or number in (float("inf"), float("-inf")):
        return DEFAULT_QUEUE_TIMEOUT
    if number <= 0:
        return None
    return min(MAX_QUEUE_TIMEOUT, number)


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


def _now() -> float:
    """The one clock the wait loop reads. Separated so a test can drive it."""
    return time.monotonic()


def _queue_spot(prompt_id: str) -> str:
    """[SPOT_RUNNING] / [SPOT_QUEUED] / ABSENT / UNKNOWN — where the prompt is.

    The two "present" answers used to be one, which made every waiting segment look
    like it was generating: the timer ran, the panel said 生成中, and an hour spent
    behind someone else's job was reported as an hour on this chain's card.
    """
    if not prompt_id:
        return ABSENT
    try:
        running, queued = _queue().get_current_queue_volatile()
    except Exception:
        return UNKNOWN
    for item in list(running):
        try:
            if item[1] == prompt_id:
                return SPOT_RUNNING
        except (TypeError, IndexError):
            continue
    for item in list(queued):
        try:
            if item[1] == prompt_id:
                return SPOT_QUEUED
        except (TypeError, IndexError):
            continue
    return ABSENT


def _live(prompt_id: str) -> str:
    """PRESENT / ABSENT / UNKNOWN — still in the queue or on the card, or was not.

    The three answers are not the same thing. Answering "yes" to a broken queue left
    the loop waiting out an hour of nothing; answering "no" would resubmit a segment
    that is still on the card. Unknown has to stay unknown.
    """
    spot = _queue_spot(prompt_id)
    return PRESENT if spot in (SPOT_RUNNING, SPOT_QUEUED) else spot


def _size_of(path: str) -> int | None:
    try:
        return os.path.getsize(path)
    except OSError:
        return None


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
    # Neither field: an entry that says nothing is not an entry that failed. Callers
    # treat "unknown" as something a person has to look at, which is the honest answer.
    return "unknown"


INTERRUPTED_MESSAGE = "execution_interrupted"


def _interrupted(entry: dict) -> bool:
    """True when ComfyUI filed this entry because someone interrupted the prompt.

    An interrupted prompt lands in the history as a plain failure (`status_str` is
    "error"), with one extra message that names the interruption. Reading only the
    string labelled a stop the user asked for as a segment that broke, and the phone
    then showed 「失败」 for a button that had worked.
    """
    status = entry.get("status") or {}
    for message in status.get("messages") or []:
        try:
            if message and message[0] == INTERRUPTED_MESSAGE:
                return True
        except (TypeError, IndexError, KeyError):
            continue
    return False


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


# Where a segment's video may be removed from. Input is deliberately absent: those are
# the user's own pictures, and a record naming one is a reference, not an artifact.
DELETABLE_TYPES = ("output", "temp")


def artifact_path(seg: dict, trust_legacy: bool = False) -> tuple[str | None, str]:
    """The one place that turns a segment record into a file path, and says how sure it is.

    Every writer and reader of `videoType`/`videoSubfolder`/`videoName` goes through here.
    That used to be three separate concatenations, and the delete path built its path
    from output/ alone regardless of the type the record had saved — so a temp result
    was never found, and an output file with the same name was removed instead.

    Returns (path, reason). The path is None when the record does not name a file
    unambiguously; `reason` then says why, and a caller about to delete must refuse
    rather than guess. `trust_legacy` is for reading only: a 1.2.0 record wrote nothing
    but the name relative to output/, which is a fine place to look for a file and a
    bad place to take one from.
    """
    name = str(seg.get("videoName") or "")
    kind = str(seg.get("videoType") or "")
    if name and kind:
        return os.path.join(_folder(kind), str(seg.get("videoSubfolder") or ""), name), ""
    if trust_legacy and seg.get("video"):
        return os.path.join(config.output_dir(), str(seg["video"])), ""
    if name or seg.get("video"):
        # Written before the type was recorded: the same name could be in output or in
        # temp, and picking one is how the wrong file gets deleted.
        return None, "type_not_recorded"
    return None, "no_video"


def _tail_token(record: dict, seg: dict) -> str:
    """What a segment's tail was before a long operation started.

    Both ways of naming it are in here, because a segment can be pointed at a tail
    without a version behind it: then the active id says nothing and the file name is
    the only thing that changed.
    """
    return "%s|%s|%s" % (seg.get("activeTailVersionId") or "", seg.get("tailFile") or "",
                         record.get("tail") or "")


def graph_seeds(prepared) -> list:
    """(node id, input name, value) for every literal seed a graph carries.

    A list is a wire to another node's output: that seed is that node's business, not
    this module's, so links are left alone. Strings of digits are read as numbers
    because a graph that travelled through a text field can hold them that way.
    """
    found = []
    if not isinstance(prepared, dict):
        return found
    for node_id, node in prepared.items():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for key in ("seed", "noise_seed"):
            value = inputs.get(key)
            if isinstance(value, bool) or isinstance(value, list):
                continue
            if isinstance(value, int):
                found.append((node_id, key, value))
            elif isinstance(value, float) and value.is_integer():
                found.append((node_id, key, int(value)))
            elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
                found.append((node_id, key, int(value.strip())))
    return found


def seeds_of(step) -> list:
    """Every seed a plan step names, however it names it."""
    if not isinstance(step, dict):
        return []
    values = [value for _node, _key, value in graph_seeds(step.get("graph") or {})]
    seed = step.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        values.append(seed)
    return values


def effective_seed(record: dict, index: int) -> int | None:
    """What segment [index] will render with now, or None when nothing names a seed."""
    plan = record.get("plan") or []
    if not 0 < index <= len(plan):
        return None
    for seg in record.get("segs") or []:
        if int(seg.get("index") or 0) == index and isinstance(seg.get("seed"), int):
            # A re-run wrote this one down: it is newer than anything in the plan.
            return int(seg["seed"])
    seeds = seeds_of(plan[index - 1])
    return seeds[0] if seeds else None


def _folders(root: str):
    """The output folder and its immediate subfolders — where a saver may put files."""
    yield root
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        path = os.path.join(root, name)
        if os.path.isdir(path):
            yield path


async def submit(prompt: dict, prompt_id: str | None = None,
                 client_id: str | None = None) -> str:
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
    # Whose socket the events for this prompt go to. The phone sends its own WebSocket
    # id with the chain (`notifyClientId`); using it is what lets the phone see this
    # segment's progress, its executing row and the preview node's frames at all.
    extra = {"client_id": (client_id or RELAY_FALLBACK_CLIENT),
             "create_time": int(time.time() * 1000)}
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
        self._loadError: str | None = None
        # One submit at a time, across every route that can start work. Two concurrent
        # submissions would put two graphs on the card, and the chain's "one segment at
        # a time" rule would be a comment instead of a fact.
        self._submit_lock: asyncio.Lock | None = None

    # -- bookkeeping -------------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return
        rows, error = store.scan_safe()
        if error:
            # An unreadable folder is not an empty history. Keep whatever is already in
            # memory and say so on every surface that reports health.
            import logging

            logging.getLogger("h3relay").error("chain records cannot be listed: %s", error)
            self._loadError = error
        for chain_id, record, problem in rows:
            if record:
                self.records[chain_id] = record
            elif problem:
                import logging

                logging.getLogger("h3relay").warning(
                    "chain %s skipped while loading: %s (the file is kept)", chain_id, problem)
        self._loaded = True

    def load_error(self) -> str | None:
        self.load()
        return self._loadError

    def resume_all(self) -> None:
        """Picks up the chains that were unfinished when this process last stopped.

        Nothing was running on the GPU while the process was down, so a chain recorded
        as running goes back to queued. What happens to the segment that was in flight
        is decided later, in [Runner._resolve_restart], and only once the queue can be
        read: at this point nothing is known about whether its prompt survived.

        The write is required. A recovery that cannot be recorded leaves the chain in
        protection mode instead of starting a loop that drives a record nobody can read.
        """
        import logging

        self.load()
        log = logging.getLogger("h3relay")
        recovered = []
        for record in self.records.values():
            if record.get("state") not in (store.RUNNING, store.QUEUED):
                continue
            record["state"] = store.QUEUED
            for seg in record.get("segs") or []:
                if seg.get("state") == SEG_SUBMITTING:
                    # No receipt: the queue may or may not have it. The id is kept and
                    # the row says so; nothing is resubmitted on a guess.
                    seg["state"] = SEG_QUEUED
                    seg["needsReconcile"] = True
                elif seg.get("state") in (SEG_RUNNING, SEG_QUEUED, SEG_EXTRACTING):
                    seg["state"] = SEG_QUEUED
                if seg.get("video") and self._recorded_video(seg):
                    # Whatever happens next, this segment already has a video on disk.
                    # Remembered here because the state above is rewritten to "queued"
                    # and the original reason — it was extracting its tail — is gone.
                    seg["restartHaveVideo"] = True
            record["restartCheck"] = True
            try:
                self.require(record)
            except StorageUnavailable as error:
                self._protect(record, "an unfinished chain could not be recorded as resumed, "
                                      "so nothing was started (%s)" % error)
                continue
            recovered.append(record["chainId"])
        if recovered:
            log.info("resuming %d chain(s): %s", len(recovered), ", ".join(recovered))
            events.log("_plugin", "resume", chains=recovered)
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
        """Every chain, oldest first — the order the sidebar has always shown."""
        self.load()
        return sorted(self.records.values(), key=lambda item: item.get("createdAt") or 0)

    def launch_order(self) -> list[dict]:
        """Every chain in the order the loop should consider them.

        Priority first, then when it was queued. A chain that is already running or
        paused keeps its place by state in [_step]; this only decides who goes next.
        """
        self.load()
        return scheduler.order(self.records.values())

    def add(self, record: dict) -> dict:
        """Stores the chain, on disk first and in memory only once the write landed.

        The other order leaves a chain the loop will happily run while no copy of it
        exists on disk: after a restart it is gone, and the phone is polling an id
        that no longer answers.
        """
        self.load()
        store.save(record)
        self.records[record["chainId"]] = record
        events.log(record["chainId"], "chain_accepted", template=record.get("templateId"),
                   segments=record.get("segments"))
        stream.publish("accepted", chainId=record["chainId"], segments=record.get("segments"))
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

    def require(self, record: dict, guarded: bool = False) -> dict:
        """Writes the record and raises [StorageUnavailable] when it did not land.

        `guarded` is for a write whose answer was computed somewhere else — on a worker
        thread, or in a previous event. It refuses to recreate a record the user deleted
        in the meantime, instead of resurrecting the chain around stale contents.
        """
        if guarded:
            chain_id = str(record.get("chainId") or "")
            if not chain_id or chain_id not in self.records or not store.exists(chain_id):
                raise RecordGone("chain %s was deleted while this work was running" % chain_id)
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
    def _commit(self, record: dict, what: str) -> dict:
        """Writes control intent, and stops the chain when it cannot be written.

        A pause or a stop the record does not carry is a request the next restart will
        not honour — the chain would come back and keep generating while the phone shows
        it as stopped. That is worth stopping for.
        """
        try:
            saved = self.require(record)
        except StorageUnavailable as error:
            self._protect(record, "the %s could not be recorded (%s)" % (what, error))
            return record
        stream.publish("chain", chainId=record.get("chainId"), state=record.get("state"),
                       segment=record.get("currentSegment"))
        return saved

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
            return self._commit(record, "pause request")
        record["state"] = store.PAUSED
        record["pauseRequested"] = False
        events.log(chain_id, "paused", segment=record.get("currentSegment"))
        return self._commit(record, "pause")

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
            return self._commit(record, "stop request")
        record["stopRequested"] = False
        record["cancelRequested"] = True
        record["cancelState"] = "pending"
        # The intent goes to disk before ComfyUI is interrupted. A crash between the
        # two used to leave a record that still said "running" with no trace of the
        # stop, and the next start treated the interrupted prompt as lost work.
        try:
            self.require(record)
        except StorageUnavailable as error:
            record["cancelRequested"] = False
            record["cancelState"] = None
            self._protect(record, "the stop could not be recorded, so nothing was "
                                  "interrupted (%s)" % error)
            return record
        outcome = self._cancel(prompt_id)
        record["cancelOutcome"] = outcome
        if outcome.get("found"):
            # The prompt had already finished. Nothing is cancelled and nothing is
            # relabelled: the request stays on the record and the loop collects the
            # video it produced, then stops.
            record["cancelRequested"] = False
            record["cancelState"] = None
            record["stopRequested"] = True
            events.log(chain_id, "cancel_after_finish", promptId=prompt_id, outcome=outcome)
            return self._commit(record, "stop request")
        if outcome["confirmed"]:
            record["cancelRequested"] = False
            record["cancelState"] = None
            return self._settle_stop(record)
        # Not confirmed: the segment may still be loading or the queue may be
        # unreadable. The loop settles it as soon as the queue says the prompt is gone.
        events.log(chain_id, "cancel_requested", promptId=prompt_id, outcome=outcome)
        return self._commit(record, "stop request")

    def _current_prompt(self, record: dict) -> str | None:
        seg = self._current_segment(record)
        return seg.get("promptId") if seg is not None else None

    def _current_segment(self, record: dict) -> dict | None:
        index = record.get("currentSegment") or 1
        for seg in record.get("segs") or []:
            if seg.get("index") == index:
                return seg
        return None

    def _cancel(self, prompt_id: str) -> dict:
        """Asks ComfyUI to drop a prompt and reports whether that can be confirmed.

        History is asked first. A prompt that already succeeded is gone from the queue
        too, so "the queue no longer has it" alone cannot tell a finished segment from
        an interrupted one — and treating the first as the second threw away the video
        that had just been written.
        """
        outcome = {"promptId": prompt_id, "interrupted": False, "dequeued": False,
                   "confirmed": False, "unknown": False, "found": False}
        if not prompt_id:
            outcome["confirmed"] = True
            return outcome
        state, entry = _history(prompt_id)
        if state == FOUND:
            # It finished on its own. Interrupting now would be pointless and reporting
            # "stopped" would erase the video it just produced.
            outcome["found"] = True
            outcome["history"] = _status(entry)
            return outcome
        if state == UNKNOWN:
            # History cannot be read, so "already finished" cannot be ruled out. The
            # interrupt and dequeue below are still issued — both are no-ops when the
            # prompt is gone — and the caller is told the verdict rests on the queue
            # alone instead of being refused a stop it asked for.
            outcome["historyUnknown"] = True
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
        if live == ABSENT and not outcome.get("historyUnknown"):
            outcome["confirmed"] = True
        elif live == ABSENT:
            # Gone from the queue, unreadable in the history: it may have finished a
            # second before the interrupt. Nothing is confirmed on half the evidence.
            outcome["unknown"] = True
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
            (item for item in self.launch_order()
             if item["state"] in (store.QUEUED, store.RUNNING) and not item.get("archived")),
            None,
        )
        if candidate is None:
            return
        self.active = candidate["chainId"]
        candidate["state"] = store.RUNNING
        self._save(candidate)
        events.log(candidate["chainId"], "chain_start", segment=candidate.get("currentSegment"))
        try:
            await self._run(candidate)
        finally:
            self.active = None

    def _dequeue(self, prompt_id: str | None) -> bool:
        """Takes a *waiting* prompt off the queue; never interrupts a running one.

        True when the prompt is not on the card afterwards — withdrawn, or already
        gone. False means it slipped onto the card and is generating after all, which
        is a different thing to report than "it was withdrawn".
        """
        if not prompt_id:
            return True
        try:
            _queue().delete_queue_item(lambda item: item[1] == prompt_id)
        except Exception:
            import logging

            logging.getLogger("h3relay").warning(
                "could not withdraw prompt %s from the queue", prompt_id)
            return False
        return _queue_spot(prompt_id) != SPOT_RUNNING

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
            # History first, for the same reason `_wait` does: a prompt that finished
            # between the request and this tick is not a cancelled segment.
            state, entry = _history(prompt_id)
            if state == UNKNOWN:
                # Readable enough to know it exists is not readable enough to decide
                # what happened. Keep the request; the next tick asks again.
                continue
            if state == FOUND:
                record["cancelRequested"] = False
                record["cancelState"] = None
                seg = self._current_segment(record)
                if seg is not None:
                    verdict = _status(entry)
                    if verdict == "success":
                        # The video is there; nothing more will be submitted, so the chain
                        # ends as stopped but keeps what it produced — registered, not
                        # orphaned, which is what "stopped" used to mean here.
                        # _settle_stop adopts it, so it is not done twice here.
                        self._settle_stop(record, "stopped by the phone")
                    elif _interrupted(entry):
                        # Our own interrupt, which ComfyUI files as a failure. Stopping is
                        # what was asked for; _settle_stop keeps any video that made it to
                        # disk before the interrupt landed.
                        self._settle_stop(record, "stopped by the phone")
                    elif verdict == "unknown":
                        # Nothing in the entry settles it. Neither stopped nor failed.
                        self._review(record, seg,
                                     "the stop could not be settled: the history entry "
                                     "says nothing about this segment")
                    else:
                        self._fail(record, seg, self._error_text(seg))
                else:
                    self._settle_stop(record, "stopped by the phone")
                continue
            live = _live(prompt_id)
            if live == ABSENT:
                record["cancelRequested"] = False
                record["cancelState"] = None
                self._settle_stop(record)
            elif live == PRESENT:
                self._cancel(prompt_id)
            elif record.get("cancelState") != "unknown":
                record["cancelState"] = "unknown"
                self._save(record)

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

            if record.get("restartCheck"):
                # The first judgement this process makes about a segment it inherited.
                # It happens here, once, and never again: `restartCheck` is cleared
                # below whatever the answer is.
                verdict = self._resolve_restart(record, seg)
                record["restartCheck"] = False
                if verdict == "extract":
                    seg.pop("restartHaveVideo", None)
                    seg["state"] = SEG_EXTRACTING
                    seg["note"] = ("the video survived the restart; only its tail frame "
                                   "was finished again")
                    try:
                        await self._finish_segment(record, seg, index)
                    except frame.FrameError as error:
                        self._fail(record, seg, "tail frame: %s [%s]"
                                   % (error, getattr(error, "code", "frame_error")))
                        return
                    except StorageUnavailable as error:
                        self._protect(record, "the recovered segment could not be recorded (%s)"
                                      % error)
                        return
                    events.log(record["chainId"], "restart_recovered", segment=index)
                    if not self._after_segment(record, index):
                        return
                    continue
                if verdict == "unknown":
                    self._review(record, seg,
                                 "this segment's prompt was acknowledged before the restart "
                                 "but is no longer in the queue or the history; its outcome "
                                 "cannot be established, so it was not resubmitted")
                    return
                if verdict == "resubmit":
                    seg["restartResubmits"] = int(seg.get("restartResubmits") or 0) + 1
                    seg.setdefault("attempts", []).append({
                        "kind": "restart_resubmit",
                        "promptId": seg.get("promptId"),
                        "at": int(time.time() * 1000),
                    })
                    events.log(record["chainId"], "restart_resubmit", segment=seg.get("index"),
                               promptId=seg.get("promptId"))
                    seg["promptId"] = None
                    seg["state"] = SEG_PENDING
                    seg["note"] = "submitted again because a restart cleared the queue"
                    try:
                        self.require(record)
                    except StorageUnavailable as error:
                        self._protect(record, "the restart resubmit could not be recorded (%s)"
                                      % error)
                        return
                    continue
                if verdict == "wait":
                    seg["state"] = SEG_RUNNING
                    self._save(record)
                else:
                    self._save(record)

            try:
                if not seg.get("promptId"):
                    # One id per hand-over, so a re-run's files cannot be mistaken for
                    # the first run's: the prefix below carries it.
                    seg["attemptId"] = "a%03d" % (len(seg.get("attempts") or []) + 1)
                    prompt = self._graph_for(record, index, seg.get("attemptId"))
                    prompt_id = str(uuid.uuid4())
                    # Written down before the queue can see the graph. If this process
                    # dies in between, the next start finds an id it can look up
                    # instead of a segment that may or may not be running. This write
                    # is required: a submit that is not on disk cannot be accounted for
                    # after a restart, so it does not happen at all.
                    seg["promptId"] = prompt_id
                    seg["state"] = SEG_SUBMITTING
                    seg["needsReconcile"] = False
                    seg["receipted"] = False
                    try:
                        self.require(record)
                    except StorageUnavailable as error:
                        self._protect(record, "the segment could not be recorded before "
                                              "submission, so nothing was sent (%s)" % error)
                        return
                    handed = await self._submit_once(
                        prompt, prompt_id, record.get("notifyClientId"))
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
                record["cancelState"] = None
                self._settle_stop(record, "stopped by the phone")
                return
            if outcome == "cancel_unconfirmed":
                # The interrupt was asked for and never confirmed. Nothing is relabelled
                # "stopped": the chain says the outcome is unknown so the phone can show
                # a prompt that may still be on the card.
                record["cancelRequested"] = False
                record["cancelState"] = "unknown"
                self._review(record, seg,
                             "the stop could not be confirmed: the queue did not report this "
                             "prompt gone, so the segment may still be running")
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
                self._fail(record, seg, "the segment did not finish within %d minutes of generating; it was cancelled" % minutes)
                return
            if outcome == "queue_timeout":
                # The card was never free, so nothing was rendered and nothing is
                # thrown away. Withdraw the waiting prompt — that never cuts a running
                # one — and stop with a name for what happened.
                withdrawn = self._dequeue(seg.get("promptId"))
                limit = _queue_timeout_seconds(record) or 0
                hours = max(1, int(round(limit / 3600.0)))
                note = ("the segment waited %d hours and never started; it was taken off the queue"
                        % hours)
                if not withdrawn:
                    note = ("the segment waited %d hours and started generating just as the "
                            "queue limit was reached" % hours)
                self._fail(record, seg, note, code="queue_timeout")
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
            if not self._after_segment(record, index):
                return

    def _after_segment(self, record: dict, index: int) -> bool:
        """Bookkeeping once a segment is complete. False when the chain stops here.

        The last segment finishing is the end of the chain. Checking the pause request
        first left a chain that could never reach "done" as long as one had been asked
        for while it was running.
        """
        if index >= record["segments"]:
            record["currentSegment"] = record["segments"]
            record["state"] = store.DONE
            record["stopRequested"] = False
            self._save(record)
            return False
        record["currentSegment"] = index + 1
        if record.get("stopRequested"):
            self._settle_stop(record)
            return False
        if record.get("pauseRequested"):
            record["pauseRequested"] = False
            record["state"] = store.PAUSED
            self._save(record)
            return False
        self._save(record)
        return True

    async def _submit_once(self, prompt: dict, prompt_id: str,
                           client_id: str | None = None) -> str:
        """Hands one graph to the queue with nothing else submitting at the same time."""
        if self._submit_lock is None:
            self._submit_lock = asyncio.Lock()
        async with self._submit_lock:
            return await submit(prompt, prompt_id, client_id)

    def _resolve_restart(self, record: dict, seg: dict) -> str:
        """"submit" / "wait" / "resubmit" / "unknown" for an inherited prompt id.

        ComfyUI keeps its history in memory, so after a restart an acknowledged prompt
        looks exactly like one that never existed. The two are told apart by what the
        record already knew: a segment that was acknowledged — `receipted`, or a state
        only reachable after the queue took it — may be submitted once more, because the
        disappearance has one explanation; a segment that was still mid-submit has none,
        and guessing would either duplicate a running job or lose a generated segment.
        """
        if seg.get("restartHaveVideo"):
            # This segment already wrote its video and only the tail of it was missing.
            # Re-rendering would spend the same GPU minutes again and could overwrite a
            # result that is sitting on disk: recover the tail instead.
            return "extract"
        if self._adopt_from_disk(record, seg):
            # The video landed but the record was not written before the process died,
            # so the record has no idea it exists. The filename is decided by the chain
            # and the attempt, so it can be found without guessing: a produced segment
            # must not be rendered a second time because its own bookkeeping lost a race.
            return "extract"
        prompt_id = seg.get("promptId")
        if not prompt_id:
            return "submit"
        state, entry = _history(prompt_id)
        if state == FOUND:
            return "wait"
        live = _live(prompt_id)
        if live == PRESENT or live == UNKNOWN or state == UNKNOWN:
            # It may still be there. `_wait` keeps watching, and its own grace rules
            # decide when an unreadable queue stops being an answer.
            return "wait"
        receipted = seg.get("receipted")
        if receipted is None:
            receipted = seg.get("state") in (SEG_RUNNING, SEG_EXTRACTING) or (
                seg.get("state") == SEG_QUEUED and not seg.get("needsReconcile"))
        if not receipted:
            return "unknown"
        if int(seg.get("restartResubmits") or 0) >= MAX_RESTART_RESUBMITS:
            return "unknown"
        return "resubmit"

    def _adopt_from_disk(self, record: dict, seg: dict) -> bool:
        """Finds this segment's video by the name the chain gave it, and records it.

        The last window in which a result could be lost: ComfyUI wrote the video, the
        process died before the record was updated, and the restart sees a prompt id
        whose history is gone. Resubmitting would spend the same minutes again and
        write a second file; the only thing missing is a filename nobody wrote down,
        and that name is `prefix` + attempt — which this side already knows.

        Only one match counts. Two files under one prefix mean the situation is not the
        simple one this is for, and guessing between them would pick the wrong video.
        """
        if seg.get("video"):
            return bool(self._recorded_video(seg))
        root = config.output_dir()
        if not root or not os.path.isdir(root):
            return False
        prefix = graph.segment_prefix(record.get("numbering") or {}, seg.get("index") or 1,
                                      seg.get("attemptId"))
        if not prefix:
            return False
        matches = []
        for folder in _folders(root):
            try:
                names = os.listdir(folder)
            except OSError:
                continue
            for name in names:
                if not name.lower().endswith(VIDEO_SUFFIXES) or not name.startswith(prefix):
                    continue
                path = os.path.join(folder, name)
                if os.path.isfile(path) and os.path.getsize(path) > 0:
                    matches.append((folder, name))
        if len(matches) != 1:
            return False
        folder, name = matches[0]
        relative = os.path.relpath(folder, root)
        subfolder = "" if relative == "." else relative.replace("\\", "/")
        seg["video"] = os.path.join(subfolder, name).replace("\\", "/")
        seg["videoType"] = "output"
        seg["videoSubfolder"] = subfolder
        seg["videoName"] = name
        seg["restartHaveVideo"] = True
        seg["note"] = "the video was on disk after the restart; it was adopted, not re-run"
        events.log(record.get("chainId"), "segment_video_adopted", segment=seg.get("index"),
                   file=seg["video"])
        try:
            self.require(record)
        except StorageUnavailable:
            # Not fatal: the in-memory record still drives this run, and the next write
            # is the one that matters for the tail.
            pass
        return True

    def _adopt(self, record: dict, seg: dict, prompt_id: str) -> bool:
        """Takes ownership of a freshly queued prompt. False when the chain gave up first.

        A stop can land while the graph is being validated and queued — that window is
        seconds long and used to be ignored, so a cancelled chain came back to life with
        a segment "running" nobody had asked for.
        """
        seg["promptId"] = prompt_id
        # ComfyUI has now taken the graph: from here on its disappearance can only mean
        # the queue was cleared, which is what makes a restart resubmit defensible.
        seg["receipted"] = True
        if record["state"] in (store.STOPPED, store.FAILED) or seg.get("state") == SEG_STOPPED:
            outcome = self._cancel(prompt_id)
            events.log(record["chainId"], "cancel_after_submit", segment=seg.get("index"),
                       outcome=outcome)
            seg["state"] = SEG_STOPPED if outcome.get("confirmed") else SEG_UNKNOWN
            seg["note"] = None if outcome.get("confirmed") else (
                "the stop was asked for while this segment was being queued; the prompt "
                "could not be confirmed gone")
            if not outcome.get("confirmed"):
                record["needsReview"] = True
            self._save(record)
            return False
        seg["state"] = SEG_RUNNING
        seg["startedAt"] = int(time.time() * 1000)
        seg.setdefault("timings", {})["submittedAt"] = seg["startedAt"]
        seg["lostCount"] = 0
        seg["needsReconcile"] = False
        try:
            self.require(record)
        except StorageUnavailable as error:
            # The prompt is on the card and the record is not. Stop driving it, keep the
            # id in memory for reconciliation, and say so.
            outcome = self._cancel(prompt_id)
            self._protect(record, "the segment was queued but its state could not be saved "
                                  "(%s); the prompt was %s" % (
                                      error,
                                      "cancelled" if outcome.get("confirmed")
                                      else "asked to cancel, not confirmed"))
            return False
        events.log(record["chainId"], "segment_submitted", segment=seg.get("index"),
                   promptId=prompt_id)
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
        record["cancelState"] = None
        record["restartCheck"] = False
        record["state"] = store.STOPPED
        record["error"] = reason
        for seg in record.get("segs") or []:
            # Only what was actually handed over is relabelled. A segment that never
            # started keeps "pending": calling it stopped made "was it ever run?" a
            # question the record could no longer answer.
            if seg.get("state") in SEG_IN_FLIGHT:
                # A segment that wrote its video before the interrupt is a result, not a
                # casualty. Relabelling it "stopped" left the file on disk with nothing
                # pointing at it, and the phone could never show that take again.
                prompt_id = seg.get("promptId")
                if prompt_id:
                    state, entry = _history(prompt_id)
                    if state == FOUND and self._adopt_video(record, seg, entry):
                        seg["state"] = SEG_DONE
                        continue
                seg["state"] = SEG_STOPPED
        events.log(record.get("chainId"), "chain_stopped",
                   segment=record.get("currentSegment"), reason=reason)
        return self._commit(record, "stop")

    def _graph_for(self, record: dict, index: int, attempt: str | None = None) -> dict:
        plan = record.get("plan") or []
        step = plan[index - 1] if len(plan) >= index else {}
        # How this segment continues from the one before it. A chain that predates the
        # field, or says nothing, keeps the original rule: the previous last frame.
        transition = graph.transition_of(step)
        # Every video of one project lands in one folder under output/. Chains accepted
        # before 1.3.16 carry no folder and stay flat, so no project moves mid-run.
        folder = graph.project_folder(record.get("numbering") or {})

        # A caller that brought its own workflow already decided the model, the LoRA
        # stack and every advanced scalar. Rebuilding from the bundled template would
        # silently swap all three, so its graph runs as given and only the tail is ours.
        brought = step.get("graph")
        if isinstance(brought, dict) and brought:
            # The files are still named by the chain, not by whatever prefix happened to
            # be in the caller's graph: the record and the folder have to agree.
            prefix = graph.segment_prefix(record.get("numbering") or {}, index, attempt)
            # The first segment may start from a picture — its own for a fresh project,
            # the parent's tail for a branch. A placeholder left in it used to travel to
            # ComfyUI as the literal string, so it is filled in or refused here.
            if index == 1:
                start = step.get("startImage")
                prepared = graph.apply_prefix(brought, prefix, folder)
                if graph.has_placeholder(prepared):
                    if not start:
                        raise graph.PlanError(
                            "the first segment's graph asks for %s but the project has no "
                            "starting picture" % graph.TAIL_PLACEHOLDER)
                    return graph.inject_tail(prepared, start)
                return prepared
            prepared = graph.apply_prefix(brought, prefix, folder)
            if transition != graph.TRANSITION_AUTO:
                # Its opening picture is already in the graph the phone painted: a
                # manually cut frame, or none at all. Nothing is swapped in here.
                return prepared
            tail = record.get("tail")
            if not tail:
                raise graph.PlanError("the previous segment produced no tail frame")
            return graph.inject_tail(prepared, tail)

        start = step.get("startImage") if index == 1 else (
            record.get("tail") if transition == graph.TRANSITION_AUTO else None)
        if index > 1 and transition == graph.TRANSITION_AUTO and not start:
            raise graph.PlanError("the previous segment produced no tail frame")
        # Each segment keeps its own wording, size, steps, seed and pictures; the tail
        # is appended after that segment's own references, never in place of one.
        return graph.build(
            record["templateId"],
            step.get("prompt") or "",
            step.get("params") or {},
            step.get("seed"),
            graph.segment_prefix(record.get("numbering") or {}, index, attempt),
            start,
            step.get("references") or [],
            index,
            transition,
            folder,
        )

    async def _wait(self, record: dict, seg: dict) -> str | None:
        """What happened to the segment. Only a confident absence counts as lost.

        Two clocks, because two different things can take too long. `generating` counts
        only the seconds the queue named this prompt as the one on the card; `waiting`
        counts only the seconds it sat in line. 1.3.7 charged both against the segment
        timeout, so a chain that queued behind an hour of other work was reported as a
        segment that ran for an hour and then cancelled — nothing had gone wrong with
        it, and the card it never touched was blamed.
        """
        prompt_id = seg["promptId"]
        timeout = _timeout_seconds(record)
        queue_limit = _queue_timeout_seconds(record)
        # The cancel branch keeps the plain wall clock: a stop was asked for, and how
        # long the queue takes to confirm it has nothing to do with either clock.
        began = _now()
        generating = 0.0
        waiting = 0.0
        seen_at = began
        spot = None
        missing_since = None
        unreadable_since = None
        while True:
            now = _now()
            # The seconds since the previous look belong to whichever clock the queue
            # named then. A look that could not read the queue belongs to neither.
            if spot == SPOT_RUNNING:
                generating += now - seen_at
            elif spot == SPOT_QUEUED:
                waiting += now - seen_at
            seen_at = now
            # Published for the phone's 「排队中 · 已排 X 分钟」 row. Memory only: this
            # moves every two seconds and a write per poll is a write per poll.
            record["queuedSec"] = int(waiting)
            record["runningSec"] = int(generating)
            record["spot"] = spot if spot in (SPOT_RUNNING, SPOT_QUEUED) else None
            if record["state"] == store.STOPPED:
                return None
            if record.get("cancelRequested"):
                # History first. A stop asked for a second too late used to relabel a
                # segment that had already produced its video as "stopped", and the file
                # was orphaned: the chain said nothing happened while the disk disagreed.
                state, entry = _history(prompt_id)
                if state == FOUND:
                    record["cancelRequested"] = False
                    record["cancelState"] = None
                    verdict = _status(entry)
                    if verdict == "success":
                        return "success"
                    if _interrupted(entry):
                        # ComfyUI files an interrupted prompt as an error. This one was
                        # interrupted because the phone asked, so the segment was not
                        # what went wrong. Keep whatever it had already written: a video
                        # that reached the disk before the interrupt is still a result.
                        if self._adopt_video(record, seg, entry):
                            seg["state"] = SEG_DONE
                        return "cancelled"
                    if verdict == "unknown":
                        # The entry settles nothing. Not a failure, and not confirmed.
                        return "cancel_unconfirmed"
                    return "error"
                spot = _queue_spot(prompt_id)
                live = PRESENT if spot in (SPOT_RUNNING, SPOT_QUEUED) else spot
                if state == UNKNOWN and live == ABSENT:
                    # The queue no longer has it, but the history cannot say whether it
                    # finished first. "Cancelled" would be a guess with a video behind
                    # it, so the answer waits for the same grace as any unreadable
                    # window and then admits it does not know.
                    unreadable_since = unreadable_since or _now()
                    if _now() - unreadable_since > UNREADABLE_GRACE_SECONDS:
                        record["cancelOutcome"] = {"promptId": prompt_id, "confirmed": False,
                                                   "unknown": True}
                        return "cancel_unconfirmed"
                elif live == ABSENT:
                    return "cancelled"
                elif live == UNKNOWN or state == UNKNOWN:
                    # Ask again; the queue may be restarting. Only give up after the
                    # same grace any other unreadable window gets.
                    unreadable_since = unreadable_since or _now()
                    if _now() - unreadable_since > UNREADABLE_GRACE_SECONDS:
                        record["cancelOutcome"] = {"promptId": prompt_id, "confirmed": False,
                                                   "unknown": True}
                        return "cancel_unconfirmed"
                else:
                    unreadable_since = None
                if _now() - began > timeout:
                    # The interruption was asked for long ago and the prompt is still on
                    # the card. Say so rather than looping forever, and do not call it
                    # stopped: nobody verified that.
                    record["cancelOutcome"] = {"promptId": prompt_id, "confirmed": False,
                                               "unknown": True}
                    return "cancel_unconfirmed"
                await asyncio.sleep(POLL_SECONDS)
                continue

            state, entry = _history(prompt_id)
            if state == FOUND:
                verdict = _status(entry)
                if verdict == "success":
                    return "success"
                if verdict == "unknown" and not _interrupted(entry):
                    # Nothing in the entry says what happened. An entry that answers
                    # nothing must not be reported as a broken segment.
                    return "unreadable"
                return "error"
            spot = _queue_spot(prompt_id)
            record["spot"] = spot if spot in (SPOT_RUNNING, SPOT_QUEUED) else None
            live = PRESENT if spot in (SPOT_RUNNING, SPOT_QUEUED) else spot
            if state == UNKNOWN or live == UNKNOWN:
                # Neither "running" nor "lost": hold the missing timer, and give up only
                # after a while — and then as "unknown", never as "lost".
                missing_since = None
                unreadable_since = unreadable_since or _now()
                if _now() - unreadable_since > UNREADABLE_GRACE_SECONDS:
                    return "unreadable"
            elif live == PRESENT:
                missing_since = None
                unreadable_since = None
            else:
                unreadable_since = None
                missing_since = missing_since or _now()
                if _now() - missing_since > LOST_GRACE_SECONDS:
                    return "lost"
            # Only the seconds the prompt was actually on the card count against the
            # segment timeout. Waiting in line has its own, much longer, backstop.
            if generating > timeout:
                return "timeout"
            if queue_limit is not None and waiting > queue_limit:
                return "queue_timeout"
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

    def _recorded_video(self, seg: dict) -> str | None:
        """The absolute path of the video this record already names, when it is there."""
        candidate, _ = artifact_path(seg)
        if candidate and os.path.isfile(candidate):
            return candidate
        # Reading may fall back to the output folder: a 1.2.0 record wrote the name
        # relative to it, and finding a file there is not the same act as deleting one.
        fallback, _ = artifact_path(seg, trust_legacy=True)
        if fallback and os.path.isfile(fallback):
            return fallback
        return None

    def _adopt_video(self, record: dict, seg: dict, entry: dict) -> bool:
        """Writes a finished video's location into the record.

        False when the history entry names no video. Used both by the ordinary finish
        path and by a stop that arrived after the prompt had already succeeded: the
        file exists either way, and a record that says "stopped" with no video behind
        it is the record that loses the video.
        """
        video = _video_of(entry or {})
        if video is None:
            return False
        seg["video"] = os.path.join(video.get("subfolder") or "",
                                    video["filename"]).replace("\\", "/")
        # The type decides where the file lives. 1.2.0 kept only the relative name and
        # then always looked in output/, so a temp file read as missing forever.
        seg["videoType"] = str(video.get("type") or "output")
        seg["videoSubfolder"] = video.get("subfolder") or ""
        seg["videoName"] = video["filename"]
        seg["finishedAt"] = int(time.time() * 1000)
        timings = seg.setdefault("timings", {})
        timings["finishedAt"] = seg["finishedAt"]
        timings["historyCompletedAt"] = seg["finishedAt"]
        if timings.get("submittedAt"):
            timings["segmentMs"] = max(0, seg["finishedAt"] - int(timings["submittedAt"]))
        events.log(record.get("chainId"), "segment_video", segment=seg.get("index"),
                   file=seg["video"], bytes=_size_of(_absolute(video)))
        return True

    async def _finish_segment(self, record: dict, seg: dict, index: int) -> None:
        entry_state, entry = _history(seg.get("promptId") or "")
        if entry and _video_of(entry) is not None:
            self._adopt_video(record, seg, entry)
        elif seg.get("video") and self._recorded_video(seg):
            # The history was cleared by a restart, but the segment's own record says
            # where the video is and the file is there. That is a result, not a loss:
            # adopt it and carry on with the tail instead of rendering again.
            events.log(record.get("chainId"), "segment_video_recovered", segment=index,
                       file=seg["video"])
            seg.setdefault("timings", {}).setdefault("finishedAt",
                                                     int(time.time() * 1000))
        else:
            raise frame.FrameError("the segment finished but produced no video", "no_video")
        absolute = self._recorded_video(seg)
        if not absolute:
            raise frame.FrameError("the segment finished but its video is not on disk",
                                   "no_video")
        # Measured once, here, beside ComfyUI's own record rather than instead of it.
        # A machine without the tools answers "unknown", which is not "fine".
        started = time.monotonic()
        seg["integrity"] = await asyncio.to_thread(integrity.check, absolute, "video")
        seg.setdefault("timings", {})["integrityMs"] = int((time.monotonic() - started) * 1000)
        if (seg["integrity"] or {}).get("status") == "invalid":
            # A file the checker says cannot be decoded is not a segment that finished.
            # Marking it done used to hand the next segment a tail cut from a broken
            # video, which starts it from a corrupt frame and fails much later, in a
            # place that says nothing about where the damage came from.
            reason = (seg["integrity"] or {}).get("reason") or "the file cannot be read"
            raise frame.FrameError("the segment's video is not readable: %s" % reason,
                                   "integrity_invalid")
        plan = record.get("plan") or []
        following = plan[index] if len(plan) > index else {}
        needs_tail = index < record["segments"] and graph.transition_of(following) == graph.TRANSITION_AUTO
        if needs_tail:
            # Cutting the tail shells out to ffmpeg and can take minutes on a long
            # clip. Run off the event loop: this thread also serves every HTTP route,
            # and the phone polls it every two seconds.
            seg["state"] = SEG_EXTRACTING
            self._save(record)
            version_id, target = tails.reserve(record["chainId"], seg, "auto")
            extract_began = time.monotonic()
            try:
                result = await asyncio.to_thread(frame.extract_tail, absolute, target)
            except frame.FrameError as error:
                # The video is already on disk and its path is already in the record, so
                # a later version can re-cut only the tail instead of regenerating the
                # segment. Nothing is guessed here: the chain stops and says which code.
                seg["tailError"] = getattr(error, "code", "frame_error")
                seg["tailSource"] = absolute
                raise
            seg["tail"] = result
            version = tails.register(record["chainId"], seg, version_id, "auto",
                                     source_video=seg.get("video"),
                                     params={"atSeconds": result.get("atSeconds"),
                                             "brightness": result.get("brightness")})
            record["tail"] = version["file"]
            seg.setdefault("timings", {})["tailExtractMs"] = int(
                (time.monotonic() - extract_began) * 1000)
            events.log(record["chainId"], "tail_extracted", segment=index,
                       version=version_id, file=version["file"])
        elif index < record["segments"]:
            # The next segment brings its own opening picture, so nothing will read a
            # tail cut from this video. `record["tail"]` keeps the last one that was
            # actually cut, for a later segment that does ask to continue.
            seg["tailSkipped"] = graph.transition_of(following)
            events.log(record["chainId"], "tail_skipped", segment=index,
                       transition=seg["tailSkipped"])
        seg["state"] = SEG_DONE
        # It was re-run for a reason: whatever the old tail change made doubtful about
        # this segment is answered by the run that just finished.
        seg["stale"] = False
        seg.pop("needsReconcile", None)
        # The video and the tail are on disk; if this write fails nobody can tell what
        # the segment produced after a restart, so it is required.
        self.require(record)

    def _fail(self, record: dict, seg: dict, message: str,
              code: str | None = None) -> None:
        """Stops the chain on a segment that did not produce a video.

        `code` is for the failures a client has to tell apart from a broken render —
        a queue that never freed up is the one that matters: the phone offers a retry,
        and offering "retry" for something that was never attempted would hide the
        queue behind a render error. Left as None for an ordinary failure.
        """
        import logging

        logging.getLogger("h3relay").warning("chain %s: segment %d failed: %s",
                                             record.get("chainId"), seg.get("index"), message)
        seg["state"] = SEG_FAILED
        seg["note"] = message
        seg["errorCode"] = code
        seg["finishedAt"] = int(time.time() * 1000)
        record["state"] = store.FAILED
        record["error"] = "segment %d: %s" % (seg["index"], message)
        record["errorCode"] = code
        record["stopRequested"] = False
        record["cancelRequested"] = False
        record["pauseRequested"] = False
        record["cancelState"] = None
        record["restartCheck"] = False
        events.log(record.get("chainId"), "segment_failed", segment=seg.get("index"),
                   message=message)
        # The reason a chain stopped is the one thing nobody can re-derive, so it is
        # written or the chain is protected.
        self._commit(record, "failure")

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
        record["stopRequested"] = False
        record["pauseRequested"] = False
        record["restartCheck"] = False
        events.log(record.get("chainId"), "segment_unknown", segment=seg.get("index"),
                   message=message)
        self._commit(record, "review flag")

    # -- repair (阶段 B) ----------------------------------------------------
    def _segment(self, record: dict, index) -> dict | None:
        for seg in record.get("segs") or []:
            if seg.get("index") == index:
                return seg
        return None

    def _idle(self, record: dict) -> str | None:
        """Why this chain may not be edited right now, or None when it may."""
        if record["state"] in (store.RUNNING, store.QUEUED):
            return "still_running"
        if self._busy(record):
            return "still_running"
        return None

    def retry_segment(self, chain_id: str, index: int, mode: str | None = None) -> dict:
        """Runs segment [index] again — alone, or with everything after it.

        The files already produced are never removed: the record stops pointing at them
        and the new run writes its own names. A user who re-runs a segment keeps the old
        video to compare against, which is the whole reason for re-running it.

        Re-running one segment used to mean re-running the rest of the chain as well,
        without asking: five finished segments could cost minutes of GPU the user never
        agreed to. When something after the target is finished, the caller must say
        which of the two it wants.
        """
        record = self.get(chain_id)
        if not record:
            return {"ok": False, "reason": "unknown_chain"}
        if index < 1 or index > record["segments"]:
            return {"ok": False, "reason": "bad_segment"}
        if record.get("archived"):
            # The loop skips archived chains by design, so a retried one would sit
            # queued and invisible. Unarchive it first, deliberately.
            return {"ok": False, "reason": "archived",
                    "message": "this chain is archived; unarchive it before re-running"}
        blocked = self._idle(record)
        if blocked:
            return {"ok": False, "reason": blocked}
        # A protected chain is waiting for a person, not for another render. Retrying it
        # cleared the flags and dropped the only trail of what the old prompt may be
        # doing on the card.
        reason = history.protected(record)
        if reason:
            return {"ok": False, "reason": "protected", "message": reason}
        following = [seg for seg in record["segs"][index:] if seg.get("state") == SEG_DONE]
        if mode not in RETRY_MODES:
            if following:
                return {"ok": False, "reason": "mode_required",
                        "message": "segments after %d are finished; choose target_only or "
                                   "target_and_following" % index,
                        "following": [seg.get("index") for seg in following]}
            mode = "target_and_following"
        touched = record["segs"][index - 1:] if mode == "target_and_following" \
            else record["segs"][index - 1:index]
        for seg in touched:
            seed_from, seed_to = self._reroll_seed(record, seg)
            seg.setdefault("attempts", []).append({
                "kind": "manual_retry", "mode": mode, "at": int(time.time() * 1000),
                "from": seg.get("state"), "promptId": seg.get("promptId"),
                "seedFrom": seed_from, "seedTo": seed_to,
            })
            seg["state"] = SEG_PENDING
            seg["promptId"] = None
            seg["note"] = None
            seg["stale"] = True
            seg.pop("needsReconcile", None)
            seg.pop("tailError", None)
            seg["restartResubmits"] = 0
            seg["lostCount"] = 0
        if mode == "target_only":
            # Kept, not re-run — but they started from a tail that is about to change,
            # so they are marked instead of silently passing as current.
            for seg in record["segs"][index:]:
                if seg.get("state") == SEG_DONE:
                    seg["stale"] = True
        # The tail the retried segment will start from is the one *before* it, so the
        # chain-level pointer has to move back — otherwise segment `index` would begin
        # from its own old last frame and the retry would be a continuation of itself.
        previous = self._segment(record, index - 1) if index > 1 else None
        record["tail"] = tails.path_of(previous) if previous else None
        record["currentSegment"] = index
        record["state"] = store.QUEUED
        record["error"] = None
        record["stopRequested"] = False
        record["pauseRequested"] = False
        record["cancelRequested"] = False
        record["cancelState"] = None
        record["restartCheck"] = False
        events.log(chain_id, "segment_retry", segment=index, mode=mode,
                   seed=effective_seed(record, index))
        self.require(record)
        self.ensure_started()
        return {"ok": True, "mode": mode, "chain": store.summary(record, with_segments=True)}

    def plan_manual_tail(self, chain_id: str, index: int, image: str) -> dict:
        """The slow half of a manual tail: copies and measures the picture, writes nothing.

        Runs on a worker thread, so it reads the record and returns a result instead of
        changing it. The old shape did the whole thing off the loop, which meant a chain
        deleted during the copy had its record written straight back afterwards.
        """
        record = self.get(chain_id)
        if not record:
            return {"ok": False, "reason": "unknown_chain"}
        if index < 1 or index >= record["segments"]:
            # The last segment hands nothing forward; a tail there would never be read.
            return {"ok": False, "reason": "bad_segment"}
        blocked = self._idle(record)
        if blocked:
            return {"ok": False, "reason": blocked}
        seg = self._segment(record, index)
        if seg is None:
            return {"ok": False, "reason": "bad_segment"}
        token = _tail_token(record, seg)
        try:
            version_id, params = tails.stage_manual(chain_id, seg, image)
        except (ValueError, OSError) as error:
            return {"ok": False, "reason": "bad_image", "message": str(error)}
        return {"ok": True, "segment": index, "image": image, "versionId": version_id,
                "params": params, "token": token}

    def commit_manual_tail(self, chain_id: str, index: int, prepared: dict) -> dict:
        """The fast half: re-reads the chain and only then records the new tail."""
        record = self.get(chain_id)
        if not record:
            # The picture was already copied for a chain that existed a moment ago, so
            # this is not a bad id: it is a chain the user deleted while the copy ran.
            return {"ok": False, "reason": "chain_deleted",
                    "message": "the chain was deleted while the picture was being copied"}
        seg = self._segment(record, index)
        if seg is None:
            return {"ok": False, "reason": "bad_segment"}
        if _tail_token(record, seg) != prepared.get("token"):
            # The tail was changed while the picture was being copied. The newer choice
            # wins; this one is already on disk as a version and stays there.
            return {"ok": False, "reason": "tail_changed",
                    "message": "this segment's tail was changed while the picture was being "
                               "copied; the newer one was kept"}
        try:
            version = tails.register(chain_id, seg, str(prepared["versionId"]), "manual",
                                     source_video=None, params=prepared.get("params") or {})
        except OSError as error:
            return {"ok": False, "reason": "bad_image", "message": str(error)}
        record["tail"] = version["file"]
        self._mark_stale(record, index)
        events.log(chain_id, "tail_manual", segment=index, version=version["id"],
                   file=prepared.get("image"))
        try:
            self.require(record, guarded=True)
        except RecordGone as error:
            return {"ok": False, "reason": "chain_deleted", "message": str(error)}
        return {"ok": True, "tail": version, "chain": store.summary(record, with_segments=True)}

    def set_manual_tail(self, chain_id: str, index: int, image: str) -> dict:
        """Uses a picture from the input folder as segment [index]'s last frame."""
        prepared = self.plan_manual_tail(chain_id, index, image)
        if not prepared.get("ok"):
            return prepared
        return self.commit_manual_tail(chain_id, index, prepared)

    def reextract_tail(self, chain_id: str, index: int) -> dict:
        """Cuts the tail of segment [index] again from its own video, as a new version."""
        record = self.get(chain_id)
        if not record:
            return {"ok": False, "reason": "unknown_chain"}
        if index < 1 or index >= record["segments"]:
            return {"ok": False, "reason": "bad_segment"}
        blocked = self._idle(record)
        if blocked:
            return {"ok": False, "reason": blocked}
        seg = self._segment(record, index)
        if seg is None or not seg.get("video"):
            return {"ok": False, "reason": "no_video"}
        source = self._recorded_video(seg)
        if not source:
            return {"ok": False, "reason": "no_video"}
        # Cutting a tail takes as long as ffmpeg needs, and the phone may meanwhile pick
        # a different one by hand. The answer carries what the tail was before the cut,
        # so committing cannot silently overwrite the newer choice.
        return {"ok": True, "source": source, "segment": index, "chainId": chain_id,
                "token": _tail_token(record, seg)}

    def commit_reextract(self, chain_id: str, index: int, source: str,
                         result: dict, token: str | None = None) -> dict:
        """Stores an already-cut tail. Separate so the cutting can run off the loop."""
        record = self.get(chain_id)
        if not record:
            return {"ok": False, "reason": "unknown_chain"}
        seg = self._segment(record, index)
        if seg is None:
            return {"ok": False, "reason": "bad_segment"}
        if token is not None and token != _tail_token(record, seg):
            return {"ok": False, "reason": "tail_changed",
                    "message": "this segment's tail was changed while the frame was being "
                               "cut; the newer one was kept"}
        version = tails.register(chain_id, seg, result["versionId"], "reextract",
                                 source_video=seg.get("video"),
                                 params={"atSeconds": result.get("atSeconds"),
                                         "brightness": result.get("brightness")})
        seg["tail"] = {"path": result.get("path"), "atSeconds": result.get("atSeconds"),
                       "brightness": result.get("brightness")}
        record["tail"] = version["file"]
        self._mark_stale(record, index)
        events.log(chain_id, "tail_reextract", segment=index, version=version["id"])
        try:
            # The frame was cut while the loop was free to delete this chain.
            self.require(record, guarded=True)
        except RecordGone as error:
            return {"ok": False, "reason": "chain_deleted", "message": str(error)}
        return {"ok": True, "tail": version, "chain": store.summary(record, with_segments=True)}

    def _reroll_seed(self, record: dict, seg: dict) -> tuple:
        """Gives a re-run segment a seed it has not used, and says which.

        Every segment of a chain is painted from the project's one seed, so re-running
        a segment with the record untouched hands back the same clip: the same prompt,
        the same tail, the same noise. That is a retry that looks like it did nothing,
        and a second render nobody asked for. A new value also differs from the segment
        before it, so the two never share their noise either.

        Returns (before, after). Both are None when the graph names no seed of its own —
        a seed wired from another node is that node's value, and rewriting it would
        break the graph the user painted.
        """
        index = int(seg.get("index") or 0)
        plan = record.get("plan") or []
        if not 0 < index <= len(plan) or not isinstance(plan[index - 1], dict):
            return None, None
        step = plan[index - 1]
        cells = graph_seeds(step.get("graph") or {})
        previous = seeds_of(step)
        if not previous:
            return None, None
        # A brought graph is what actually runs, so a graph whose seeds are all wires has
        # nothing here of its own to change. Rolling a value that only reaches the record
        # would put a new seed on a clip painted from the same noise as before — the very
        # thing this method exists to prevent, wearing a number that says otherwise.
        brought = step.get("graph")
        if isinstance(brought, dict) and brought and not cells:
            return None, None
        # What the new value has to differ from: this segment's own last seed, and the
        # one the segment before it renders with.
        avoid = set(previous)
        if index > 1:
            avoid.update(seeds_of(plan[index - 2]))
        new = random.randint(0, SEED_MAX)
        for _ in range(16):
            if new not in avoid:
                break
            new = random.randint(0, SEED_MAX)
        if cells:
            for node_id, key, _value in cells:
                step["graph"][node_id]["inputs"][key] = new
        if isinstance(step.get("seed"), int) and not isinstance(step.get("seed"), bool):
            step["seed"] = new
        # Written down so the phone can show what this segment renders with now.
        seg["seed"] = new
        return previous[0], new

    def _mark_stale(self, record: dict, index: int) -> None:
        """Everything after a changed tail no longer started from what it started from."""
        for seg in record.get("segs") or []:
            if int(seg.get("index") or 0) > index and seg.get("state") == SEG_DONE:
                seg["stale"] = True

    def plan_verify(self, chain_id: str, index: int, kind: str = "video") -> dict:
        """Where the file is, and the state the check started from. Writes nothing.

        Decoding a long clip takes seconds and runs on a worker thread; the answer is
        stored afterwards, by [commit_verify], where the record can be looked at again.
        """
        record = self.get(chain_id)
        if not record:
            return {"ok": False, "reason": "unknown_chain"}
        seg = self._segment(record, index)
        if seg is None:
            return {"ok": False, "reason": "bad_segment"}
        if kind == "tail":
            path = tails.path_of(seg)
            if path:
                path = os.path.join(config.input_dir(), path)
        else:
            path = self._recorded_video(seg) if seg.get("video") else None
            if path is None and (seg.get("video") or seg.get("videoName")):
                # The record names a file the disk does not have. Handing the checker the
                # place it should be lets it answer "not on disk" instead of "nothing was
                # recorded", which would blame the wrong side.
                path, _ = artifact_path(seg)
                if path is None:
                    path, _ = artifact_path(seg, trust_legacy=True)
        return {"ok": True, "segment": index, "kind": kind, "path": path}

    def commit_verify(self, chain_id: str, index: int, kind: str, result: dict) -> dict:
        """Stores what a check found, after looking at the chain again."""
        record = self.get(chain_id)
        if not record:
            # The chain was deleted while the file was being decoded. Discarding the
            # answer is right; writing it back would recreate the record.
            return {"ok": False, "reason": "chain_deleted",
                    "message": "the chain was deleted while this check was running"}
        seg = self._segment(record, index)
        if seg is None:
            return {"ok": False, "reason": "bad_segment"}
        target = "integrity" if kind != "tail" else "tailIntegrity"
        seg[target] = result
        record["segmentsChecked"] = int(record.get("segmentsChecked") or 0) + 1
        events.log(chain_id, "integrity", segment=index, kind=kind,
                   status=result.get("status"), reason=result.get("reason"))
        # Required, not best effort: a check whose answer never reached the disk would be
        # reported as a success and gone by the next page load.
        try:
            self.require(record, guarded=True)
        except RecordGone as error:
            return {"ok": False, "reason": "chain_deleted", "message": str(error)}
        return {"ok": True, "segment": index, "kind": kind, "result": result,
                "brief": integrity.brief(result)}

    def verify_segment(self, chain_id: str, index: int, kind: str = "video") -> dict:
        """Checks one recorded file is really there and readable. Never re-renders."""
        planned = self.plan_verify(chain_id, index, kind)
        if not planned.get("ok"):
            return planned
        result = integrity.check(planned.get("path"), "image" if kind == "tail" else "video")
        return self.commit_verify(chain_id, index, kind, result)

    def archive(self, chain_id: str, flag: bool = True) -> dict:
        record = self.get(chain_id)
        if not record:
            return {"ok": False, "reason": "unknown_chain"}
        reason = history.protected(record)
        if reason:
            return {"ok": False, "reason": "protected", "message": reason}
        history.archive(record, flag)
        events.log(chain_id, "archived" if flag else "unarchived")
        self.require(record)
        return {"ok": True, "chain": store.summary(record)}

    def events_of(self, chain_id: str, limit: int = 200) -> list[dict]:
        return events.read(chain_id, limit)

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
        if item.get("promptId"):
            row["promptId"] = item["promptId"]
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
                    "promptId": seg.get("promptId"),
                }))
            # Every version of this segment's tail, newest first, with the one later
            # segments actually start from marked. An older version still resolves:
            # nothing was overwritten, so `?tail=v001` can still be handed back.
            for version in reversed(tails.versions(seg)):
                name = str(version.get("file") or "")
                if not name:
                    continue
                files.append({
                    "index": seg["index"], "kind": "tail", "path": name,
                    "subfolder": os.path.dirname(name), "filename": os.path.basename(name),
                    "type": "input",
                    "versionId": version.get("id"),
                    "active": version.get("id") == seg.get("activeTailVersionId"),
                    "source": version.get("source"),
                    "bytes": version.get("bytes"),
                    "sizeKnown": version.get("bytes") is not None,
                    "createdAt": version.get("createdAt"),
                })
            if not tails.versions(seg):
                tail = seg.get("tail")
                if isinstance(tail, dict) and tail.get("path"):
                    # A 1.2.1 chain: one file, kept where the cutter put it.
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
    def _deletable_roots(self) -> tuple[str, ...]:
        """The folders a chain's own artifacts may be removed from, fully resolved."""
        return tuple(os.path.realpath(_folder(kind)) for kind in DELETABLE_TYPES)

    def _referenced_elsewhere(self, chain_id: str, target: str) -> str | None:
        """The other chain pointing at this same file, if one does.

        Two projects can name one result — copying a project reuses the video on purpose.
        Removing it from under the copy would leave a chain that plays nothing, so the
        file stays and the answer names the chain that still wants it.
        """
        self.load()
        for other_id, other in self.records.items():
            if other_id == chain_id:
                continue
            for seg in other.get("segs") or []:
                path, _ = artifact_path(seg, trust_legacy=True)
                if path and os.path.realpath(path) == target and os.path.isfile(path):
                    return other_id
        return None

    def _project_folder(self, record: dict) -> str | None:
        """This chain's own folder under output/, fully resolved, or None.

        Flat chains (accepted before 1.3.16, or a saver that leaves no folder) have none.
        Since 1.3.17 the folder may name up to three levels (series/chapter/project). The
        check that it still lands inside output/ and has no more levels than that is what
        keeps this from ever naming output/ itself or anything outside it.
        """
        folder = graph.project_folder(record.get("numbering") or {})
        root = config.output_dir()
        if not folder or not root:
            return None
        if len(folder.split("/")) > graph.MAX_FOLDER_DEPTH:
            return None
        base = os.path.realpath(root)
        path = os.path.realpath(os.path.join(base, folder))
        if path == base or not path.startswith(base + os.sep):
            return None
        return path

    def _tail_folder(self, chain_id: str) -> str | None:
        """This chain's own folder under `input/h3_tails/`, fully resolved, or None."""
        folder = config.input_dir()
        if not folder or not chain_id:
            return None
        parent = os.path.realpath(os.path.join(folder, tails.TAILS_DIR))
        root = os.path.realpath(os.path.join(parent, chain_id))
        if os.path.dirname(root) != parent or os.path.basename(root) != chain_id:
            return None
        return root

    def _tail_holder(self, chain_id: str, root: str) -> str | None:
        """The other chain whose record still names a picture inside `root`.

        Tails are per-chain, but a branch draft points back at its parent's tail
        (`branchStart.tail`), and a copied record may keep the original's version list.
        Removing the folder under one of those would leave a chain that cannot start.
        """
        self.load()
        prefix = root + os.sep
        for other_id, other in self.records.items():
            if other_id == chain_id:
                continue
            names = []
            start = other.get("branchStart")
            if isinstance(start, dict) and start.get("tail"):
                names.append(start["tail"])
            for seg in other.get("segs") or []:
                for version in seg.get("tailVersions") or []:
                    if version.get("file"):
                        names.append(version["file"])
                if seg.get("tailFile"):
                    names.append(seg["tailFile"])
                tail = seg.get("tail")
                if isinstance(tail, dict) and tail.get("path"):
                    names.append(tail["path"])
            for name in names:
                if not isinstance(name, str) or not name:
                    continue
                resolved = os.path.realpath(os.path.join(config.input_dir() or "",
                                                         name.replace("\\", "/")))
                if resolved.startswith(prefix) or resolved == root:
                    return other_id
        return None

    def forget(self, chain_id: str, delete_outputs: bool = False) -> dict:
        """Deletes one record the user asked to delete; never anything else by accident.

        Refused while the chain is running or still in ComfyUI's queue: the file is the
        only place that says what is on the card. Videos are kept unless the caller
        explicitly asked for them; with `delete_outputs` the chain's own tail pictures
        (`input/h3_tails/<chain>/`, never shown anywhere else) go too, unless another
        chain still points at them. The number of tail pictures removed is `tailsRemoved`.

        Each file is resolved through [artifact_path] — the same function the record was
        written with — and is only removed when the record states both the type and the
        name, the result lands inside output or temp, and no other chain names it. A
        record that cannot prove all three keeps its file and says why in `skipped`; a
        delete that removes nothing is still a successful record delete, and the caller
        has to be able to tell those two apart.
        """
        record = self.get(chain_id)
        if not record:
            return {"removed": False, "reason": "unknown_chain"}
        if record["state"] in (store.RUNNING, store.QUEUED) or self._busy(record):
            return {"removed": False, "reason": "still_running"}
        removed = []
        skipped = []
        if delete_outputs:
            roots = self._deletable_roots()
            for seg in record.get("segs") or []:
                label = str(seg.get("video") or seg.get("videoName") or "")
                target, why = artifact_path(seg)
                if target is None:
                    if why != "no_video":
                        skipped.append({"file": label, "reason": why})
                    continue
                resolved = os.path.realpath(target)
                if not any(resolved.startswith(root + os.sep) for root in roots):
                    skipped.append({"file": label, "reason": "outside_output"})
                    continue
                if not os.path.isfile(resolved):
                    skipped.append({"file": label, "reason": "missing"})
                    continue
                holder = self._referenced_elsewhere(chain_id, resolved)
                if holder:
                    skipped.append({"file": label, "reason": "shared", "chainId": holder})
                    continue
                try:
                    os.remove(resolved)
                    removed.append(label)
                except OSError as error:
                    skipped.append({"file": label, "reason": "in_use", "message": str(error)})
            # The project's folder goes too once nothing is left in it: a kept file (shared
            # with another chain, in use) leaves it non-empty and the folder stays. A
            # nested folder (series/chapter/project) is walked up the same way: a parent
            # goes only once it is empty, and the walk stops before output/ itself.
            folder = self._project_folder(record)
            root = os.path.realpath(config.output_dir() or "")
            current = folder
            while current and current != root and current.startswith(root + os.sep):
                try:
                    os.rmdir(current)
                except OSError:
                    break
                parent = os.path.dirname(current)
                if parent == current:
                    break
                current = parent
        tails_removed = 0
        if delete_outputs:
            # The chain's own tail pictures: only ever written under input/h3_tails/<id>/
            # and named after this chain, so the folder goes with the chain — unless a
            # branch draft or a copied record still points inside it.
            root = self._tail_folder(chain_id)
            if root and os.path.isdir(root):
                holder = self._tail_holder(chain_id, root)
                if holder:
                    skipped.append({"file": "%s/%s" % (tails.TAILS_DIR, chain_id),
                                    "reason": "shared", "chainId": holder})
                else:
                    count = sum(len(files) for _base, _dirs, files in os.walk(root))
                    try:
                        shutil.rmtree(root)
                        tails_removed = count
                    except OSError:
                        tails_removed = 0
        try:
            store.delete(chain_id)
        except OSError as error:
            # Whatever was already unlinked stays unlinked. Reporting "nothing happened"
            # would leave the caller unable to find out which files are gone.
            return {"removed": False, "reason": "could_not_delete", "message": str(error),
                    "files": removed, "skipped": skipped, "tailsRemoved": tails_removed}
        self.records.pop(chain_id, None)
        return {"removed": True, "files": removed, "skipped": skipped,
                "tailsRemoved": tails_removed}


RUNNER = Runner()
