"""Chain records on disk.

One small JSON file per chain under ComfyUI's user directory. Written after every
state change, so a ComfyUI restart — or this plugin being reloaded — resumes from
what actually happened rather than from what the phone remembers.

Nothing here is deleted on its own: a finished chain stays readable so the phone can
still show its outcome weeks later. The one way a record goes away is an explicit,
user-initiated delete (the sidebar button), because the user is the only one who
knows a chain is no longer wanted.

A record that cannot be read is never thrown away either. It is reported by
[problems] with the reason it failed, so a shrunken history is explained rather
than silent.
"""

import itertools
import json
import logging
import os
import re
import threading
import time

from . import config

LOGGER = logging.getLogger("h3relay")

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

QUEUED = "queued"
RUNNING = "running"
PAUSED = "paused"
DONE = "done"
FAILED = "failed"
STOPPED = "stopped"
UNKNOWN = "unknown"

TERMINAL = (DONE, FAILED, STOPPED)

# 1 was the implicit shape of 1.2.0 and earlier (no `schemaVersion` field at all).
# 2 adds schemaVersion, planHashVersion, needsReview and cancelRequested.
# 3 adds attempts, tail versions, timings, integrity, priority and archival.
SCHEMA_VERSION = 3

# Why a record could not be read. Only MISSING is normal.
MISSING = "missing"
CORRUPT = "corrupt"
PERMISSION = "permission"
SCHEMA = "schema"

BACKUP_DIR = ".backup"

# The sidebar polls /h3relay/info every couple of seconds, and that route carries both
# of these. Each one walks the chains folder (and the backup folder), so uncached the
# poll turned into two full directory scans plus a stat per file every tick — competing
# for the same loop that is writing the segments. A few seconds of staleness is
# invisible on a footer number and a list of unreadable files.
CACHE_SECONDS = 3.0
_cache: dict[tuple, tuple[float, object]] = {}


def _cached(name: str, produce):
    # Keyed by the folder as well as the name: if CHAINS_PATH is ever pointed somewhere
    # else, the previous folder's numbers must not answer for this one.
    key = (name, config.CHAINS_PATH)
    now = time.monotonic()
    hit = _cache.get(key)
    if hit is not None and now - hit[0] < CACHE_SECONDS:
        return hit[1]
    value = produce()
    _cache[key] = (now, value)
    return value


def invalidate() -> None:
    """Anything that writes the folder calls this, so a delete is never masked."""
    _cache.clear()


class StoreUnavailable(OSError):
    """The chains folder itself could not be listed. Not the same as "no chains"."""


def _version_of(raw: dict) -> int | None:
    """The record's schema version, or None when it predates the field.

    A hand-edited or half-written file can carry anything here. `int()` on "abc"
    used to raise out of [read], and one bad file took the whole listing down with it.
    """
    if "schemaVersion" not in raw:
        return None
    value = raw.get("schemaVersion")
    if isinstance(value, bool):
        raise ValueError("schemaVersion is a boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError("schemaVersion is not a whole number: %r" % (value,))


def valid_id(chain_id: str) -> bool:
    return bool(chain_id) and bool(ID_PATTERN.match(chain_id))


def _path(chain_id: str) -> str:
    return os.path.join(config.CHAINS_PATH, chain_id + ".json")


# One lock per chain, held while its file is being replaced. The loop writes, and so do
# the worker threads that verify a segment or take a tail picture; two writers on one
# chain used to share the single `<id>.json.tmp` name, so one could rename a half-written
# file into place while the other was still filling it.
_CHAIN_LOCKS: dict[str, threading.RLock] = {}
_CHAIN_LOCKS_GUARD = threading.Lock()
_TMP_SEQUENCE = itertools.count(1)


def _lock_for(chain_id: str) -> threading.RLock:
    with _CHAIN_LOCKS_GUARD:
        lock = _CHAIN_LOCKS.get(chain_id)
        if lock is None:
            lock = threading.RLock()
            _CHAIN_LOCKS[chain_id] = lock
        return lock


def exists(chain_id: str) -> bool:
    """Whether this chain still has a file.

    Asked before a write that was prepared elsewhere: work that started ten seconds ago
    may finish after the user deleted the chain, and a plain save would put the record
    back — pointing at files this delete either removed or refused to remove.
    """
    return bool(valid_id(chain_id)) and os.path.isfile(_path(chain_id))


def save(record: dict) -> dict:
    """Writes the record and returns it; raises if the bytes did not reach the disk.

    Flushed and fsynced before the rename: without that a power cut can leave a file
    that exists, has the right name, and is empty — the chain would look like it never
    recorded the segment it is actually running.
    """
    path = _path(record["chainId"])
    with _lock_for(record["chainId"]):
        if _is_legacy(path):
            # A record from an older schema is copied aside before its first rewrite. If
            # that copy cannot be made, the original is left exactly as it is: an upgrade
            # must never be the moment a record becomes unrecoverable.
            if backup(record["chainId"]) is None:
                raise OSError("the original record could not be backed up before rewriting it")
        record["schemaVersion"] = SCHEMA_VERSION
        record["updatedAt"] = int(time.time() * 1000)
        # Unique per write: a shared name lets one writer rename another's half-written
        # bytes into place. The temporary file is gone either way, so nothing accumulates.
        tmp = "%s.%d-%d.tmp" % (path, os.getpid(), next(_TMP_SEQUENCE))
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        try:
            # The rename itself has to reach the disk too, or the old file comes back.
            folder = os.open(config.CHAINS_PATH, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)
        except (AttributeError, OSError):
            pass  # Windows cannot fsync a directory; the file sync above is all there is.
    invalidate()
    return record


def _is_legacy(path: str) -> bool:
    """True when the file on disk predates `schemaVersion`."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(4096)
    except OSError:
        return False
    return bool(head) and b'"schemaVersion"' not in head


def load(chain_id: str) -> dict | None:
    """The record, or None. Use [read] when the reason for None matters."""
    record, _ = read(chain_id)
    return record


def read(chain_id: str) -> tuple[dict | None, str | None]:
    """(record, problem). `problem` is None for a healthy record or MISSING."""
    if not valid_id(chain_id):
        return None, MISSING
    path = _path(chain_id)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        return None, MISSING
    except PermissionError:
        LOGGER.error("chain %s cannot be read: permission denied", chain_id)
        return None, PERMISSION
    except (ValueError, UnicodeDecodeError) as error:
        LOGGER.error("chain %s is not valid JSON: %s", chain_id, type(error).__name__)
        return None, CORRUPT
    except OSError as error:
        LOGGER.error("chain %s cannot be read: %s", chain_id, type(error).__name__)
        return None, PERMISSION
    if not isinstance(raw, dict) or not raw.get("chainId"):
        LOGGER.error("chain %s has no chainId", chain_id)
        return None, CORRUPT
    try:
        version = _version_of(raw)
    except ValueError as error:
        # Isolated to this one file: the rest of the folder still reads normally.
        LOGGER.error("chain %s: %s", chain_id, error)
        return None, SCHEMA
    if version is not None and version > SCHEMA_VERSION:
        # Written by a newer plugin. Reading it anyway would let this version write
        # a shape it does not understand back over it.
        LOGGER.error("chain %s uses schema %s, newer than %d", chain_id, version, SCHEMA_VERSION)
        return None, SCHEMA
    if version is None or version < SCHEMA_VERSION:
        raw = _migrate(raw)
    return raw, None


def _migrate(record: dict) -> dict:
    """Fills in what 1.2.0 records did not carry, in memory only.

    The file is rewritten by the next `save` of that chain, which is also when the
    original is copied into `chains/.backup/` (see [backup]). A record that never
    changes again keeps its 1.2.0 bytes, which read exactly the same.
    """
    record.setdefault("schemaVersion", SCHEMA_VERSION)
    record.setdefault("needsReview", False)
    record.setdefault("cancelRequested", False)
    record.setdefault("pauseRequested", False)
    record.setdefault("stopRequested", False)
    # Added in schema 3. Defaults are deliberately neutral: an old chain must not look
    # as if it had been reordered, archived or checked when it never was.
    record.setdefault("priority", 0)
    record.setdefault("queuedAt", record.get("createdAt"))
    record.setdefault("archived", False)
    record.setdefault("archivedAt", None)
    record.setdefault("cancelState", None)
    record.setdefault("segmentsChecked", 0)
    if not isinstance(record.get("segs"), list):
        record["segs"] = []
    for seg in record["segs"]:
        if isinstance(seg, dict):
            seg.setdefault("state", "pending")
            # 1.2.0 kept the video as a flat "subfolder/name" string. The type was
            # lost then, so it stays unknown until a new run records one.
            seg.setdefault("videoType", None)
            seg.setdefault("attempts", [])
            seg.setdefault("tailVersions", [])
            seg.setdefault("timings", {})
            seg.setdefault("integrity", None)
            seg.setdefault("stale", False)
    return record


def backup(chain_id: str) -> str | None:
    """Copies the current file into `chains/.backup/` before its first rewrite.

    Returns the copy's path, or None when there was nothing to copy. Never raises:
    a backup that cannot be written must not stop the chain from being saved.
    """
    path = _path(chain_id)
    if not os.path.exists(path):
        return None
    folder = os.path.join(config.CHAINS_PATH, BACKUP_DIR)
    try:
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, chain_id + ".json")
        with open(path, "rb") as source, open(target, "wb") as sink:
            payload = source.read()
            sink.write(payload)
            sink.flush()
            os.fsync(sink.fileno())
        # A backup that cannot be read back is not a backup. Verifying it here is what
        # lets `save` treat "no copy" as a hard stop instead of a warning.
        if os.path.getsize(target) != len(payload):
            LOGGER.error("chain %s: the backup copy is a different size", chain_id)
            return None
        json.loads(payload.decode("utf-8"))
        invalidate()
        return target
    except (OSError, ValueError) as error:
        LOGGER.warning("could not back up chain %s: %s", chain_id, type(error).__name__)
        return None


def all_records() -> list[dict]:
    out = []
    for chain_id, record, _ in scan_safe()[0]:
        if record:
            out.append(record)
    out.sort(key=lambda item: item.get("createdAt") or 0)
    return out


def scan() -> list[tuple[str, dict | None, str | None]]:
    """Every record file as (chain id, record or None, problem or None).

    An unreadable folder raises instead of returning nothing: "there are no chains" and
    "the folder cannot be read" look identical to a caller that only sees an empty list,
    and one of them means the user's history appears to have vanished.
    """
    try:
        names = os.listdir(config.CHAINS_PATH)
    except OSError as error:
        raise StoreUnavailable("the chains folder cannot be read: %s" % type(error).__name__)
    out = []
    for name in sorted(names):
        if not name.endswith(".json"):
            continue
        chain_id = name[:-5]
        record, problem = read(chain_id)
        if record is None and problem == MISSING:
            continue
        out.append((chain_id, record, problem))
    return out


def scan_safe() -> tuple[list[tuple[str, dict | None, str | None]], str | None]:
    """(rows, error). For read-only callers that must still answer when the folder fails."""
    try:
        return scan(), None
    except StoreUnavailable as error:
        return [], str(error)


def _problems() -> list[dict]:
    out = []
    for chain_id, record, problem in scan_safe()[0]:
        if record is None and problem:
            out.append({"chainId": chain_id, "problem": problem})
    return out


def problems() -> list[dict]:
    """Records that exist on disk but cannot be used, with the reason."""
    return [dict(item) for item in _cached("problems", _problems)]


def delete(chain_id: str) -> bool:
    """Removes one record file. Raises on failure so the caller can report it.

    The caller is responsible for refusing to delete a chain that is still running.
    """
    if not valid_id(chain_id):
        return False
    path = _path(chain_id)
    # The same lock a save takes: a delete that lands between two writes of one chain
    # must not leave the record behind, and a save that starts after it must not bring
    # it back.
    with _lock_for(chain_id):
        try:
            os.remove(path)
        except FileNotFoundError:
            return False
    try:
        folder = os.open(config.CHAINS_PATH, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    except (AttributeError, OSError):
        pass
    # Cleared here rather than left to expire: a delete the footer still counts, or an
    # unreadable file still listed after it was removed, looks like the delete failed.
    invalidate()
    return True


def _usage_bytes() -> int:
    total = 0
    for folder in (config.CHAINS_PATH, os.path.join(config.CHAINS_PATH, BACKUP_DIR)):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in names:
            try:
                total += os.path.getsize(os.path.join(folder, name))
            except OSError:
                continue
    return total


def usage_bytes() -> int:
    """What the records and their backups take, for the sidebar footer."""
    return int(_cached("usage", _usage_bytes))


def new_record(chain_id: str, template_id: str, template_hash: str, plan: list[dict],
               numbering: dict, policy: dict) -> dict:
    """`plan` is one entry per segment: prompt, params, references, seed.

    The chain is fixed at submission — finishing it is the server's job, and nothing
    is appended to a chain that is already running.
    """
    now = int(time.time() * 1000)
    segments = len(plan)
    return {
        "schemaVersion": SCHEMA_VERSION,
        "chainId": chain_id,
        "templateId": template_id,
        "templateHash": template_hash,
        "segments": segments,
        "plan": plan,
        "numbering": numbering,
        "policy": policy,
        "state": QUEUED,
        "currentSegment": 1,
        "claimed": False,
        "error": None,
        "createdAt": now,
        "updatedAt": now,
        "needsReview": False,
        "pauseRequested": False,
        "stopRequested": False,
        "cancelRequested": False,
        # Persisted control intent: "pending" while a hard stop is unconfirmed,
        # "unknown" once waiting on it stopped being honest.
        "cancelState": None,
        "priority": 0,
        "queuedAt": now,
        "archived": False,
        "archivedAt": None,
        "segs": [
            {"index": index + 1, "state": "pending", "promptId": None, "video": None,
             "videoType": None, "tail": None, "note": None,
             "attemptId": None, "attempts": [], "tailVersions": [],
             "activeTailVersionId": None, "timings": {"createdAt": now},
             "integrity": None, "stale": False}
            for index in range(segments)
        ],
    }


def summary(record: dict, with_segments: bool = False) -> dict:
    """The short form the phone reads on reconnect: where it got to, and why it stopped.

    `with_segments` is off by default: a list of fifty chains each carrying every
    segment is megabytes of JSON for a progress bar that reads six numbers. The single
    chain route turns it on for callers that do want the rows.
    """
    segs = record.get("segs") or []
    done = sum(1 for seg in segs if seg.get("state") == "done")
    failed = next((seg for seg in segs if seg.get("state") == "failed"), None)
    body = {
        "chainId": record.get("chainId"),
        "prefix": _chain_name(record),
        "state": record.get("state"),
        "segment": record.get("currentSegment"),
        "of": record.get("segments"),
        "done": done,
        "stage": _stage(record),
        "promptId": _current_prompt(record),
        # A pause asked for while a segment is still generating: the chain keeps
        # running until that segment's video is in, then stops by itself.
        "pauseRequested": bool(record.get("pauseRequested")),
        # A stop asked for while a segment is still generating: the chain stops once
        # that segment is in and kept, rather than throwing away minutes of work.
        "stopRequested": bool(record.get("stopRequested")),
        # A hard stop asked for while a segment is still generating: the prompt is being
        # cancelled and the chain only reports stopped once the queue agrees it is gone.
        "cancelRequested": bool(record.get("cancelRequested")),
        # The segment's outcome could not be established and nobody may guess it. The
        # phone shows this as "需人工确认" rather than as a failure it can retry.
        "needsReview": bool(record.get("needsReview")),
        "templateId": record.get("templateId"),
        "claimed": bool(record.get("claimed")),
        "error": record.get("error"),
        "failedAt": failed.get("index") if failed else None,
        "startedAt": record.get("createdAt"),
        "updatedAt": record.get("updatedAt"),
        "schemaVersion": record.get("schemaVersion") or 1,
        "planHashVersion": record.get("planHashVersion") or 1,
        # The chain stopped because its own state could not be written; the phone shows
        # 「状态保存失败，任务已进入保护状态」 instead of a bare failure.
        "storageFailed": bool(record.get("storageFailed")),
        # A hard stop whose prompt is not yet confirmed gone. The chain is still
        # reporting "running", and the sidebar says 「正在停止」 from this field rather
        # than from the state, which is what keeps "stopped" honest.
        "cancelState": record.get("cancelState"),
        "archived": bool(record.get("archived")),
        "priority": int(record.get("priority") or 0),
        "needsReconcile": any(seg.get("needsReconcile") for seg in segs),
        "checked": sum(1 for seg in segs if (seg.get("integrity") or {}).get("status") == "valid"),
        "broken": sum(1 for seg in segs if (seg.get("integrity") or {}).get("status") == "invalid"),
        "stale": sum(1 for seg in segs if seg.get("stale")),
        "tails": sum(1 for seg in segs if seg.get("tailVersions")),
        "parentChainId": record.get("parentChainId"),
        "parentSegmentIndex": record.get("parentSegmentIndex"),
        "queuedAt": record.get("queuedAt") or record.get("createdAt"),
        "archivedAt": record.get("archivedAt"),
        # Why the chain stopped, when the reason is one a client acts on differently
        # from a broken render (`queue_timeout`: nothing was generated at all).
        "errorCode": record.get("errorCode"),
        # Time the current segment spent waiting in line and time it spent on the card.
        # Two numbers because they mean opposite things: one is why nothing has happened
        # yet, the other is how long it has been working.
        "queuedSec": int(record.get("queuedSec") or 0),
        "runningSec": int(record.get("runningSec") or 0),
        # "on_card" / "in_line" / None. The phone says 「排队中」 from this instead of
        # guessing from the state, which cannot tell waiting from generating.
        "spot": record.get("spot"),
    }
    if with_segments:
        body["segments"] = segs
    return body


def _chain_name(record: dict) -> str:
    """What the files of this chain are called, without the segment number."""
    numbering = record.get("numbering") or {}
    base = str(numbering.get("prefix") or "").strip()
    if base:
        return base
    return "h3_seq" if bool(numbering.get("auto", True)) else "h3"


def _stage(record: dict) -> str | None:
    current = record.get("currentSegment")
    for seg in record.get("segs") or []:
        if seg.get("index") == current:
            return seg.get("state")
    return None


def _current_prompt(record: dict) -> str | None:
    current = record.get("currentSegment") or 1
    for seg in record.get("segs") or []:
        if seg.get("index") == current:
            return seg.get("promptId")
    return None
