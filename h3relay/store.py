"""Chain records on disk.

One small JSON file per chain under ComfyUI's user directory. Written after every
state change, so a ComfyUI restart — or this plugin being reloaded — resumes from
what actually happened rather than from what the phone remembers.

No file here is ever deleted: a finished chain stays readable so the phone can
still show its outcome weeks later.
"""

import json
import os
import re
import time

from . import config

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

QUEUED = "queued"
RUNNING = "running"
PAUSED = "paused"
DONE = "done"
FAILED = "failed"
STOPPED = "stopped"
UNKNOWN = "unknown"


def valid_id(chain_id: str) -> bool:
    return bool(chain_id) and bool(ID_PATTERN.match(chain_id))


def _path(chain_id: str) -> str:
    return os.path.join(config.CHAINS_PATH, chain_id + ".json")


def save(record: dict) -> dict:
    """Writes the record and returns it; raises if the bytes did not reach the disk.

    Flushed and fsynced before the rename: without that a power cut can leave a file
    that exists, has the right name, and is empty — the chain would look like it never
    recorded the segment it is actually running.
    """
    record["updatedAt"] = int(time.time() * 1000)
    path = _path(record["chainId"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    try:
        # The rename itself has to reach the disk too, or the old file comes back.
        folder = os.open(config.CHAINS_PATH, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    except (AttributeError, OSError):
        pass  # Windows cannot fsync a directory; the file sync above is all there is.
    return record


def load(chain_id: str) -> dict | None:
    if not valid_id(chain_id):
        return None
    try:
        with open(_path(chain_id), "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None
    except Exception:
        return None


def all_records() -> list[dict]:
    out = []
    try:
        names = os.listdir(config.CHAINS_PATH)
    except OSError:
        return out
    for name in sorted(names):
        if not name.endswith(".json"):
            continue
        record = load(name[:-5])
        if record:
            out.append(record)
    out.sort(key=lambda item: item.get("createdAt") or 0)
    return out


def new_record(chain_id: str, template_id: str, template_hash: str, plan: list[dict],
               numbering: dict, policy: dict) -> dict:
    """`plan` is one entry per segment: prompt, params, references, seed.

    The chain is fixed at submission — finishing it is the server's job, and nothing
    is appended to a chain that is already running.
    """
    now = int(time.time() * 1000)
    segments = len(plan)
    return {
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
        "segs": [
            {"index": index + 1, "state": "pending", "promptId": None, "video": None,
             "tail": None, "note": None}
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
        # A pause asked for while a segment is still generating: the chain keeps
        # running until that segment's video is in, then stops by itself.
        "pauseRequested": bool(record.get("pauseRequested")),
        # A stop asked for while a segment is still generating: the chain stops once
        # that segment is in and kept, rather than throwing away minutes of work.
        "stopRequested": bool(record.get("stopRequested")),
        "templateId": record.get("templateId"),
        "claimed": bool(record.get("claimed")),
        "error": record.get("error"),
        "failedAt": failed.get("index") if failed else None,
        "startedAt": record.get("createdAt"),
        "updatedAt": record.get("updatedAt"),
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
