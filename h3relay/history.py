"""History is a query, not a folder scan.

The sidebar asks "the failed ones this week" and the answer must not depend on how
many thousand chains happen to be on disk, nor may it load every graph to answer. The
filter runs on the record in memory and the page is cut afterwards, so paging cannot
duplicate or drop a row.
"""

# A record may not be archived while anything about it is still undecided: archival is
# for finished business, and "needs a person" is not finished.
PROTECTED_FLAGS = ("needsReview", "storageFailed", "cancelRequested", "stopRequested",
                   "pauseRequested")
SAFE_STATES = ("done", "failed", "stopped")
UNSAFE_STATES = ("queued", "running", "paused", "unknown")

STATUS_GROUPS = {
    "active": ("running",),
    "waiting": ("queued", "paused"),
    "finished": ("done", "stopped"),
    "failed": ("failed",),
}


def protected(record: dict) -> str | None:
    """Why this record may not be bulk-cleared or archived, or None when it may."""
    for flag in PROTECTED_FLAGS:
        if record.get(flag):
            return flag
    state = record.get("state")
    if state in UNSAFE_STATES:
        return state
    if record.get("cancelState") in ("pending", "unknown"):
        return "cancel_unknown"
    for seg in record.get("segs") or []:
        if seg.get("state") == "unknown":
            return "segment_unknown"
    return None


def matches(record: dict, *, q: str | None, status: str | None, template: str | None,
            archived: str, since: int | None, until: int | None,
            attention: bool | None) -> bool:
    # One vocabulary for every caller: "hide" (default), "only", "all". A boolean here
    # used to be compared against this string and quietly emptied the result.
    if archived == "only" and not record.get("archived"):
        return False
    if archived not in ("only", "all") and record.get("archived"):
        return False
    if status:
        group = STATUS_GROUPS.get(status)
        if group:
            if record.get("state") not in group:
                return False
            if status == "failed" and record.get("state") == "failed" and not protected(record):
                # A plain failure is still a failure; only the group name is loose.
                pass
        elif record.get("state") != status:
            return False
    if template and record.get("templateId") != template:
        return False
    created = int(record.get("createdAt") or 0)
    if since is not None and created < since:
        return False
    if until is not None and created > until:
        return False
    if attention is not None and bool(protected(record)) != attention:
        return False
    if q:
        needle = q.strip().lower()
        if needle:
            haystack = "%s %s" % (record.get("chainId") or "",
                                  (record.get("numbering") or {}).get("prefix") or "")
            if needle not in haystack.lower():
                return False
    return True


def query(records: list[dict], *, q: str | None = None, status: str | None = None,
          template: str | None = None, archived: str = "hide",
          since: int | None = None, until: int | None = None,
          attention: bool | None = None, limit: int = 50, offset: int = 0):
    """(page, total). Newest first; archived chains are excluded unless asked for."""
    if archived not in ("hide", "only", "all"):
        archived = "hide"
    chosen = [record for record in records
              if matches(record, q=q, status=status, template=template, archived=archived,
                         since=since, until=until, attention=attention)]
    chosen.sort(key=lambda item: int(item.get("createdAt") or 0), reverse=True)
    return chosen[offset:offset + limit], len(chosen)


def archive(record: dict, flag: bool = True) -> dict:
    """Marks a record as archived (or not). Metadata only: no file is touched."""
    if flag:
        reason = protected(record)
        if reason:
            raise ValueError(reason)
    record["archived"] = bool(flag)
    record["archivedAt"] = int(__import__("time").time() * 1000) if flag else None
    return record
