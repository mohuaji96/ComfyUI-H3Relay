"""Tail frames as versions, never as one file that gets overwritten.

A tail is the only thing connecting segment N to segment N+1. Rewriting it in place
would silently change what already ran, and make "which picture did segment 4 start
from" unanswerable. Every cut therefore lands in its own file, and the segment points
at the version it used.

The segment's own number is part of the path, not just the chain's. With a directory
per chain only, segment 1 and segment 2 both cut their first tail as `v001.png` and
the second one overwrote the first — a branch built on segment 1 then started from
segment 2's picture. Files live under the input folder so a workflow can load them by
relative name: `h3_tails/<chainId>/segment_001/v001.png`.

A version is claimed with an exclusive create, so two cuts racing in the same segment
cannot be handed the same number, and nothing ever reuses one: the next number is the
highest one either the record or the folder has seen.
"""

import os
import re
import shutil
import threading

from . import config

TAILS_DIR = "h3_tails"
SOURCES = ("auto", "manual", "reextract")

_VERSION_FILE = re.compile(r"^v(\d+)\.png$")
# One lock for every chain: the only thing it protects is choosing a number and
# creating the file that claims it, which is microseconds of work.
_lock = threading.Lock()


def _base() -> str:
    folder = config.input_dir()
    if not folder:
        raise OSError("the server's input folder is not known")
    return folder


def _segment_name(seg: dict) -> str:
    index = int(seg.get("index") or 1)
    return "segment_%03d" % max(1, index)


def root(chain_id: str) -> str:
    """The chain's folder. 1.2.x tails sit directly in here and stay readable."""
    path = os.path.join(_base(), TAILS_DIR, chain_id)
    os.makedirs(path, exist_ok=True)
    return path


def segment_root(chain_id: str, seg: dict) -> str:
    path = os.path.join(root(chain_id), _segment_name(seg))
    os.makedirs(path, exist_ok=True)
    return path


def relative(chain_id: str, seg: dict, version_id: str) -> str:
    return "%s/%s/%s/%s.png" % (TAILS_DIR, chain_id, _segment_name(seg), version_id)


def absolute(chain_id: str, seg: dict, version_id: str) -> str:
    return os.path.join(segment_root(chain_id, seg), "%s.png" % version_id)


def _disk_ids(chain_id: str, seg: dict) -> int:
    """The highest number this segment's folder already holds, 0 when it is empty."""
    highest = 0
    try:
        names = os.listdir(segment_root(chain_id, seg))
    except OSError:
        return 0
    for name in names:
        match = _VERSION_FILE.match(name)
        if match:
            highest = max(highest, int(match.group(1)))
    return highest


def next_id(chain_id: str, seg: dict) -> str:
    """v001, v002… never reusing a number, even after a version was removed.

    The record alone is not enough: a cut whose registration never happened still left
    a file behind, and handing that number out again would overwrite it.
    """
    used = 0
    for version in seg.get("tailVersions") or []:
        digits = str(version.get("id") or "")[1:]
        if digits.isdigit():
            used = max(used, int(digits))
    used = max(used, _disk_ids(chain_id, seg))
    return "v%03d" % (used + 1)


def reserve(chain_id: str, seg: dict, source: str) -> tuple[str, str]:
    """(version id, absolute path to write). The caller writes the picture.

    The file is created empty before it is returned. Whoever gets the path back owns
    that number: a second caller in the same segment finds the name taken, moves on to
    the next one, and cannot overwrite a picture another cut is about to write.
    """
    if source not in SOURCES:
        raise ValueError("unknown tail source %r" % source)
    with _lock:
        number = int(next_id(chain_id, seg)[1:])
        while True:
            version_id = "v%03d" % number
            target = absolute(chain_id, seg, version_id)
            try:
                handle = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                number += 1
                continue
            os.close(handle)
            return version_id, target


def register(chain_id: str, seg: dict, version_id: str, source: str,
             source_video: str | None = None, params: dict | None = None,
             note: str | None = None) -> dict:
    """Records a written version and makes it the one later segments start from."""
    target = absolute(chain_id, seg, version_id)
    if not os.path.isfile(target):
        raise OSError("the tail picture was not written: %s" % target)
    size = os.path.getsize(target)
    if size <= 0:
        raise OSError("the tail picture is empty: %s" % target)
    version = {
        "id": version_id,
        "file": relative(chain_id, seg, version_id),
        "source": source,
        "sourceVideo": source_video,
        "params": params or {},
        "note": note,
        "createdAt": int(__import__("time").time() * 1000),
        "bytes": size,
    }
    versions = seg.setdefault("tailVersions", [])
    versions.append(version)
    # `seg["tail"]` stays the dict the frame cutter returned (path, bytes, …); the name
    # a workflow loads is kept separately so both readings stay unambiguous.
    seg["tailFile"] = version["file"]
    seg["activeTailVersionId"] = version_id
    seg.pop("tailError", None)
    return version


def stage_manual(chain_id: str, seg: dict, image: str) -> tuple[str, dict]:
    """Copies and checks a picture the user picked; returns (version id, its params).

    The original stays where it is: this plugin does not move or rewrite anything the
    user put in the input folder, it only reads it once. The copy is measured before it
    is handed back, so a truncated or mislabelled file is refused instead of becoming
    the picture the next segment starts from.

    Split from [register] because this half is the slow one and runs on a worker thread.
    It creates a file and returns what it found; it does not touch the segment, which
    belongs to a record only the loop may write.
    """
    from . import graph, integrity

    reason = graph.outside_input(image)
    if reason:
        raise ValueError(reason)
    source = os.path.join(config.input_dir(), image.replace("\\", "/"))
    if not os.path.isfile(source):
        raise ValueError("%s is not a file in the input folder" % image)
    verdict = integrity.check(source, "image")
    if verdict.get("status") != "valid":
        raise ValueError("%s is not a picture this server can read (%s)"
                         % (image, verdict.get("reason") or verdict.get("status")))
    version_id, target = reserve(chain_id, seg, "manual")
    shutil.copy2(source, target)
    if integrity.check(target, "image").get("status") != "valid":
        raise ValueError("%s was copied but the copy cannot be read back" % image)
    return version_id, {"copiedFrom": image}


def adopt_manual(chain_id: str, seg: dict, image: str, note: str | None = None) -> dict:
    """Copies a picture into a new version and registers it in one go."""
    version_id, params = stage_manual(chain_id, seg, image)
    return register(chain_id, seg, version_id, "manual", source_video=None,
                    params=params, note=note)


def versions(seg: dict) -> list[dict]:
    return list(seg.get("tailVersions") or [])


def active(seg: dict) -> dict | None:
    wanted = seg.get("activeTailVersionId")
    for version in seg.get("tailVersions") or []:
        if version.get("id") == wanted:
            return version
    return None


def path_of(seg: dict) -> str | None:
    """The relative name a workflow should load, or None when no tail exists."""
    version = active(seg)
    if version:
        return version.get("file")
    name = seg.get("tailFile")
    if isinstance(name, str) and name:
        return name
    # 1.2.0 kept the cutter's answer here; reading it keeps its chains continuable.
    tail = seg.get("tail")
    if isinstance(tail, dict):
        return tail.get("path")
    return tail or None
