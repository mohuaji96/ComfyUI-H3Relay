"""Tail frames as versions, never as one file that gets overwritten.

A tail is the only thing connecting segment N to segment N+1. Rewriting it in place
would silently change what already ran, and make "which picture did segment 4 start
from" unanswerable. Every cut therefore lands in its own file, and the segment points
at the version it used.

Files live under the input folder so a workflow can load them by relative name:
`h3_tails/<chainId>/v001.png`.
"""

import os
import shutil

from . import config

TAILS_DIR = "h3_tails"
SOURCES = ("auto", "manual", "reextract")


def _base() -> str:
    folder = config.input_dir()
    if not folder:
        raise OSError("the server's input folder is not known")
    return folder


def root(chain_id: str) -> str:
    path = os.path.join(_base(), TAILS_DIR, chain_id)
    os.makedirs(path, exist_ok=True)
    return path


def relative(chain_id: str, version_id: str) -> str:
    return "%s/%s/%s.png" % (TAILS_DIR, chain_id, version_id)


def absolute(chain_id: str, version_id: str) -> str:
    return os.path.join(root(chain_id), "%s.png" % version_id)


def next_id(seg: dict) -> str:
    """v001, v002… never reusing a number, even after a version was removed."""
    used = 0
    for version in seg.get("tailVersions") or []:
        digits = str(version.get("id") or "")[1:]
        if digits.isdigit():
            used = max(used, int(digits))
    return "v%03d" % (used + 1)


def reserve(chain_id: str, seg: dict, source: str) -> tuple[str, str]:
    """(version id, absolute path to write). The caller writes the picture."""
    if source not in SOURCES:
        raise ValueError("unknown tail source %r" % source)
    version_id = next_id(seg)
    return version_id, absolute(chain_id, version_id)


def register(chain_id: str, seg: dict, version_id: str, source: str,
             source_video: str | None = None, params: dict | None = None,
             note: str | None = None) -> dict:
    """Records a written version and makes it the one later segments start from."""
    target = absolute(chain_id, version_id)
    if not os.path.isfile(target):
        raise OSError("the tail picture was not written: %s" % target)
    version = {
        "id": version_id,
        "file": relative(chain_id, version_id),
        "source": source,
        "sourceVideo": source_video,
        "params": params or {},
        "note": note,
        "createdAt": int(__import__("time").time() * 1000),
        "bytes": os.path.getsize(target),
    }
    versions = seg.setdefault("tailVersions", [])
    versions.append(version)
    # `seg["tail"]` stays the dict the frame cutter returned (path, bytes, …); the name
    # a workflow loads is kept separately so both readings stay unambiguous.
    seg["tailFile"] = version["file"]
    seg["activeTailVersionId"] = version_id
    seg.pop("tailError", None)
    return version


def adopt_manual(chain_id: str, seg: dict, image: str, note: str | None = None) -> dict:
    """Copies a picture the user picked into its own version file.

    The original stays where it is: this plugin does not move or rewrite anything the
    user put in the input folder, it only reads it once.
    """
    from . import graph

    reason = graph.outside_input(image)
    if reason:
        raise ValueError(reason)
    source = os.path.join(config.input_dir(), image.replace("\\", "/"))
    if not os.path.isfile(source):
        raise ValueError("%s is not a file in the input folder" % image)
    version_id, target = reserve(chain_id, seg, "manual")
    shutil.copy2(source, target)
    return register(chain_id, seg, version_id, "manual", source_video=None,
                    params={"copiedFrom": image}, note=note)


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
