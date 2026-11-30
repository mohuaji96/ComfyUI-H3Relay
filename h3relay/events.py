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


def next_seq() -> int:
    """Monotonic within this process: what an event stream needs to resume from."""
    global _seq
    with _lock:
        _seq += 1
        return _seq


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


def read(chain_id: str, limit: int = 200) -> list[dict]:
    """The last `limit` rows, oldest first. An unreadable log reads as empty."""
    rows = []
    try:
        with open(path(chain_id), "r", encoding="utf-8") as handle:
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
    return rows[-limit:]


def since(chain_id: str, seq: int) -> list[dict]:
    return [row for row in read(chain_id, limit=1000) if int(row.get("seq") or 0) > seq]
