"""A best-effort event stream, with polling as the thing that actually has to work.

Nothing in the runner depends on this module: publishing is fire-and-forget, a client
that never connects loses nothing, and every event carries the same facts the detail
route would return. A dropped stream costs a reconnect, not a task.
"""

import asyncio
import json
import time

from . import events

_subscribers: set = set()
_last_seq = 0
HEARTBEAT_SECONDS = 20.0


def publish(event: str, **fields) -> None:
    """Tells connected clients that something changed. Never blocks, never raises."""
    global _last_seq
    row = {"seq": events.next_seq(), "at": int(time.time() * 1000), "event": event}
    for key, value in fields.items():
        if value is not None:
            row[key] = value
    _last_seq = row["seq"]
    for queue in list(_subscribers):
        try:
            queue.put_nowait(row)
        except Exception:
            _subscribers.discard(queue)


def last_seq() -> int:
    return _last_seq


def subscribers() -> int:
    return len(_subscribers)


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
    queue: asyncio.Queue = asyncio.Queue(maxsize=256)
    _subscribers.add(queue)
    try:
        await response.write(b": connected\n\n")
        while True:
            try:
                row = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_SECONDS)
                payload = json.dumps(row, ensure_ascii=False)
                await response.write(("id: %s\ndata: %s\n\n" % (row["seq"], payload)).encode("utf-8"))
            except asyncio.TimeoutError:
                await response.write(b": keep-alive\n\n")
    except (ConnectionResetError, asyncio.CancelledError, RuntimeError):
        pass
    finally:
        _subscribers.discard(queue)
    return response
