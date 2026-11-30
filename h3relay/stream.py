"""A best-effort event stream, with polling as the thing that actually has to work.

Nothing in the runner depends on this module: publishing is fire-and-forget, a client
that never connects loses nothing, and every event carries the same facts the detail
route would return. A dropped stream costs a reconnect, not a task.

Two things are kept for the reconnect. Every event gets a sequence number that survives
a restart (`events.next_seq`), and the last few are held in memory so a client coming
back with `Last-Event-ID` is told what it missed instead of silently skipping it. When
the gap is older than the buffer, the client is told to `reset` — that is a re-poll, not
a hidden hole.
"""

import asyncio
import json
import time
from collections import deque

from . import events

_subscribers: set = set()
_last_seq = 0
# Enough to cover a screen going to sleep and waking up again; anything older is asked
# to re-poll rather than replayed from disk.
RECENT = 128
_recent: deque = deque(maxlen=RECENT)
HEARTBEAT_SECONDS = 20.0
QUEUE_SIZE = 256


class _Subscriber:
    """A queue plus the flag that says the client is too slow to keep up."""

    __slots__ = ("queue", "overflow")

    def __init__(self) -> None:
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_SIZE)
        self.overflow = asyncio.Event()


def publish(event: str, **fields) -> None:
    """Tells connected clients that something changed. Never blocks, never raises."""
    global _last_seq
    row = {"seq": events.next_seq(), "at": int(time.time() * 1000), "event": event}
    for key, value in fields.items():
        if value is not None:
            row[key] = value
    _last_seq = row["seq"]
    _recent.append(row)
    for subscriber in list(_subscribers):
        try:
            subscriber.queue.put_nowait(row)
        except Exception:
            # A client that cannot drain the queue has missed events it will never be
            # told about. Marking it and closing the stream is honest; continuing to
            # heartbeat would leave it showing a stale chain that looks live.
            subscriber.overflow.set()
            _subscribers.discard(subscriber)


def last_seq() -> int:
    """The newest number a client could have seen.

    Not `_last_seq` alone: that counter starts at zero in every new process, so a
    `reset` sent just after a restart carried a number smaller than the one the client
    was already holding, which reads as "nothing new" rather than "re-poll".
    """
    return max(_last_seq, events.current_seq())


def subscribers() -> int:
    return len(_subscribers)


def _missed(after: int) -> tuple[list, bool]:
    """Rows newer than `after`, and whether they are all still in the buffer."""
    if after < 0:
        return [], True
    known = last_seq()
    if after >= known:
        # Nothing has happened since the client left. It is up to date, not missing.
        return [], True
    if not _recent:
        # Numbers were issued (some before this process started) but the rows are not
        # held here, so the gap cannot be filled. An empty buffer used to answer
        # "complete", which told a reconnecting client there was nothing to see.
        return [], False
    oldest = _recent[0]["seq"]
    if after + 1 < oldest:
        # The gap is wider than what is kept: say so instead of pretending.
        return [], False
    return [row for row in _recent if row["seq"] > after], True


def _requested_seq(request) -> int:
    raw = request.headers.get("Last-Event-ID") or request.query.get("lastEventId") or ""
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return -1


async def handle(request):
    """Server-sent events: one JSON per line, heartbeat comments in between."""
    from aiohttp import web  # type: ignore

    response = web.StreamResponse(headers={
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-store",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    })
    await response.prepare(request)
    subscriber = _Subscriber()
    _subscribers.add(subscriber)

    async def send(row: dict) -> None:
        payload = json.dumps(row, ensure_ascii=False)
        await response.write(("id: %s\ndata: %s\n\n" % (row["seq"], payload)).encode("utf-8"))

    try:
        await response.write(b": connected\n\n")
        after = _requested_seq(request)
        if after >= 0:
            rows, complete = _missed(after)
            if rows:
                for row in rows:
                    await send(row)
            if not complete:
                # Older than the buffer: the client re-polls instead of carrying a gap
                # it cannot see.
                await send({"seq": last_seq(), "at": int(time.time() * 1000),
                            "event": "reset", "reason": "missed_events",
                            "since": after})
        while True:
            if subscriber.overflow.is_set():
                await send({"seq": last_seq(), "at": int(time.time() * 1000),
                            "event": "overflow", "reason": "client_too_slow"})
                break
            try:
                row = await asyncio.wait_for(subscriber.queue.get(), timeout=HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                await response.write(b": keep-alive\n\n")
                continue
            await send(row)
    except (ConnectionResetError, asyncio.CancelledError, RuntimeError):
        pass
    finally:
        _subscribers.discard(subscriber)
    return response
