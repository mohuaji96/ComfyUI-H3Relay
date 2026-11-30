"""One JSON object per line, per chain: what happened, when, and what changed.

The relay loop wakes every two seconds. Writing a row on every wake-up would turn a
quiet chain into a megabyte of "nothing happened", so callers log transitions only.

Nothing in here may raise into a caller: the log is evidence, not a dependency. A
chain must never fail to run because its diary could not be written.
"""

import json
import os
import threading
import time

from . import config

EVENTS_DIR = "events"
# A chain that runs for weeks must not grow one unbounded file; the previous
# generation is kept as .1 so a diagnosis still has something to look back at.
MAX_BYTES = 4 * 1024 * 1024
MAX_TEXT = 300

_lock = threading.Lock()
_seq = 0


def folder() -> str:
    path = os.path.join(config.BASE_DIR, EVENTS_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def path(chain_id: str) -> str:
    return os.path.join(folder(), "%s.jsonl" % chain_id)


_SEQ_FILE = ".seq"


def _seq_path() -> str:
    return os.path.join(folder(), _SEQ_FILE)


def _stored_seq() -> int:
    """The highest sequence number a previous process handed out.

    `_seq` used to start at 0 on every start, so a client that reconnected with
    `Last-Event-ID: 40` after a restart asked for events newer than 40 while the new
    process was numbering from 1 — it would have waited forever for numbers that were
    never going to be issued again.
    """
    try:
        with open(_seq_path(), "r", encoding="utf-8") as handle:
            return max(0, int(handle.read().strip() or 0))
    except (OSError, ValueError):
        return 0


_seq = _stored_seq()


def _persist_seq(value: int) -> None:
    """Best effort: a lost counter costs a replay, never a chain."""
    try:
        tmp = _seq_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(str(value))
        os.replace(tmp, _seq_path())
    except OSError:
        pass


def current_seq() -> int:
    """The highest number handed out so far, including by a previous process."""
    with _lock:
        return _seq


def next_seq() -> int:
    """Monotonic across restarts: what an event stream resumes from."""
    global _seq
    with _lock:
        _seq += 1
        value = _seq
    _persist_seq(value)
    return value


def _clip(value):
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + "…"
    if isinstance(value, dict):
        return {key: _clip(item) for key, item in list(value.items())[:20]}
    if isinstance(value, (list, tuple)):
        return [_clip(item) for item in list(value)[:20]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:MAX_TEXT]


def log(chain_id: str, event: str, **fields) -> dict | None:
    """Appends one row. Returns it, or None when even that was impossible."""
    if not chain_id:
        return None
    row = {"seq": next_seq(), "at": int(time.time() * 1000),
           "chainId": chain_id, "event": event}
    for key, value in fields.items():
        if value is not None:
            row[key] = _clip(value)
    try:
        target = path(chain_id)
        try:
            if os.path.getsize(target) > MAX_BYTES:
                os.replace(target, target + ".1")
        except OSError:
            pass
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        return None
    return row


def _read_file(target: str) -> list[dict]:
    rows = []
    try:
        with open(target, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return rows


def read(chain_id: str, limit: int = 200) -> list[dict]:
    """The last `limit` rows, oldest first. An unreadable log reads as empty.

    The rotated `.1` generation is read too: a chain that ran long enough to rotate
    used to lose the beginning of its own story, which is exactly the part a diagnosis
    asks for.
    """
    target = path(chain_id)
    rows = _read_file(target + ".1") + _read_file(target)
    if not rows:
        return []
    rows.sort(key=lambda row: (row.get("at") or 0, row.get("seq") or 0))
    return rows[-limit:]


def since(chain_id: str, seq: int) -> list[dict]:
    return [row for row in read(chain_id, limit=1000) if int(row.get("seq") or 0) > seq]
