"""One ZIP that answers "what actually happened to this chain".

The package is for handing to someone else, so it carries state and never content:
no videos, no reference pictures, no absolute paths, no credentials. Prompts and the
full graph are available, but only when the operator ticks for them, because both can
carry private wording and model paths.

Building a package must never change a chain's state: it reads, it zips, it returns.
"""

import hashlib
import io
import json
import os
import re
import zipfile

from . import config, events, integrity, store

_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")
_SECRET_KEYS = ("token", "password", "secret", "authorization", "cookie", "apikey", "key")


def _sanitize(value, depth: int = 0):
    """Absolute paths collapse to their last part; credentials disappear entirely."""
    if depth > 8:
        return "…"
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if any(word in str(key).lower() for word in _SECRET_KEYS):
                out[key] = "<redacted>"
            else:
                out[key] = _sanitize(item, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, depth + 1) for item in value[:200]]
    if isinstance(value, str):
        text = value
        if _ABSOLUTE.match(text):
            text = "<path>" + os.sep + os.path.basename(text.replace("\\", "/"))
        return text[:2000]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:200]


def _segment_rows(record: dict) -> list[dict]:
    rows = []
    for seg in record.get("segs") or []:
        row = {key: seg.get(key) for key in (
            "index", "state", "attemptId", "promptId", "videoType", "videoName",
            "finishedAt", "note", "needsReconcile", "lostCount", "restartResubmits",
            "tailError", "tailSource", "stale", "staleReason")}
        row["timings"] = seg.get("timings") or {}
        row["integrity"] = seg.get("integrity") or {}
        row["tailVersions"] = [
            {key: version.get(key) for key in ("id", "source", "createdAt", "bytes", "note")}
            for version in seg.get("tailVersions") or []
        ]
        row["attempts"] = [
            {key: attempt.get(key) for key in
             ("attemptId", "promptId", "state", "startedAt", "finishedAt", "error")}
            for attempt in seg.get("attempts") or []
        ]
        rows.append(_sanitize(row))
        rows[-1]["index"] = seg.get("index")
    return rows


def build(record: dict, *, include_prompts: bool = False,
          include_graph: bool = False) -> bytes:
    """The diagnostic ZIP. `record` is read, never written."""
    chain_id = record.get("chainId") or "chain"
    summary = _sanitize(store.summary(record))
    detail = {
        "summary": summary,
        "segments": _segment_rows(record),
        "schemaVersion": record.get("schemaVersion"),
        "planDigestVersion": record.get("planHashVersion"),
        "archive": {"archived": bool(record.get("archived")),
                    "archivedAt": record.get("archivedAt")},
        "parent": {"chainId": record.get("parentChainId"),
                   "segment": record.get("parentSegmentIndex")},
    }
    if include_prompts:
        detail["plan"] = [{"index": position + 1, "prompt": (step.get("prompt") or "")[:4000],
                           "params": _sanitize(step.get("params") or {}),
                           "seed": step.get("seed"),
                           "references": list(step.get("references") or [])}
                          for position, step in enumerate(record.get("plan") or [])]
    if include_graph:
        detail["graphs"] = [{"index": position + 1, "graph": _sanitize(step.get("graph"))}
                            for position, step in enumerate(record.get("plan") or [])
                            if isinstance(step.get("graph"), dict)]

    result_rows = []
    for seg in record.get("segs") or []:
        for line in seg.get("files") or []:
            result_rows.append(_sanitize(line))

    environment = {
        "pluginVersion": __import__("h3relay").VERSION,
        "schemaVersion": store.SCHEMA_VERSION,
        "tools": integrity.tools(),
        "diskFreeBytes": config.disk_free_bytes(),
        "baseDirName": os.path.basename(config.BASE_DIR.rstrip("\\/")),
        "python": "%d.%d" % __import__("sys").version_info[:2],
        "comfyuiVersion": _comfy_version(),
    }

    buffer = io.BytesIO()
    manifest = []
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        def put(name: str, payload: bytes, purpose: str) -> None:
            bundle.writestr(name, payload)
            manifest.append({"file": name, "purpose": purpose,
                             "bytes": len(payload),
                             "sha256": hashlib.sha256(payload).hexdigest()})

        put("chain.json", json.dumps(detail, ensure_ascii=False, indent=2).encode("utf-8"),
            "任务与分段状态、耗时、尾帧版本与完整性检查结果")
        put("events.jsonl",
            json.dumps(_sanitize(events.read(chain_id, limit=1000)), ensure_ascii=False).encode("utf-8"),
            "结构化事件日志（脱敏）")
        put("environment.json", json.dumps(environment, ensure_ascii=False, indent=2).encode("utf-8"),
            "插件与工具版本、磁盘余量")
        put("results.json", json.dumps(result_rows, ensure_ascii=False, indent=2).encode("utf-8"),
            "产出文件清单（仅文件名与大小）")
        put("manifest.json", json.dumps({"files": manifest}, ensure_ascii=False, indent=2).encode("utf-8"),
            "本清单：每个文件的用途与 SHA256")
    return buffer.getvalue()


def _comfy_version() -> str | None:
    try:
        import comfy  # type: ignore

        return str(getattr(comfy, "__version__", "")) or None
    except Exception:
        return None
