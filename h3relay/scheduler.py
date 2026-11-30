"""Relay runs one chain at a time; this only decides which waiting one is next.

Order is priority first, then oldest first — FIFO unless the user says otherwise.

Nothing here can preempt: a segment already on the card is someone's three minutes of
GPU, and switching under it would throw that away. Priority is therefore a property of
"has not started yet", which is also why the API refuses to change it afterwards.
"""

MAX_PRIORITY = 100
MIN_PRIORITY = -100


def priority(record: dict) -> int:
    try:
        value = int(record.get("priority") or 0)
    except (TypeError, ValueError):
        return 0
    return max(MIN_PRIORITY, min(MAX_PRIORITY, value))


def set_priority(record: dict, value) -> dict:
    """Only a chain that has not started may be reordered.

    A paused chain is not "not started": it may have finished four segments and be
    waiting halfway through the fifth. Calling that a new job would let the sidebar
    present a reorder as if nothing had run yet.
    """
    if record.get("state") != "queued":
        raise ValueError("only a chain that has not started can be reordered")
    if any(seg.get("state") != "pending" or seg.get("promptId") or seg.get("attempts")
           for seg in record.get("segs") or []):
        raise ValueError("this chain has already been worked on, so it cannot be reordered")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("priority must be a whole number")
    number = int(value)
    if number != value:
        raise ValueError("priority must be a whole number")
    if not MIN_PRIORITY <= number <= MAX_PRIORITY:
        # Refused rather than clamped: a caller that asked for 500 should be told the
        # range, not silently given 100 and left to wonder why nothing changed.
        raise ValueError("priority must be between %d and %d" % (MIN_PRIORITY, MAX_PRIORITY))
    record["priority"] = number
    return record


def order(records) -> list:
    return sorted(records, key=lambda item: (-priority(item), int(item.get("createdAt") or 0)))


def waiting(records) -> list:
    return [record for record in order(records) if record.get("state") == "queued"]


def snapshot(records, active: str | None) -> dict:
    rows = []
    for position, record in enumerate(waiting(records), start=1):
        rows.append({
            "position": position,
            "chainId": record.get("chainId"),
            "prefix": (record.get("numbering") or {}).get("prefix"),
            "priority": priority(record),
            "segments": record.get("segments"),
            "createdAt": record.get("createdAt"),
        })
    return {"active": active, "waiting": rows}
