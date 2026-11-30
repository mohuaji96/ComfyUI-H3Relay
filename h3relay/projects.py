"""Project packages: export, import, copy, branch.

A package is the plan, not the bytes: prompts, settings, graphs and the *names* of the
pictures, never the pictures and never the videos. Importing produces a draft that
sits in its own folder until a person submits it — an import must not start a GPU job
by itself, because a ZIP is something that arrives from elsewhere.

Every name inside a package is checked again on arrival. A path in a ZIP is a claim by
the sender, not a fact about this machine.
"""

import io
import json
import os
import zipfile

from . import config, graph, store, templates

PACKAGE_VERSION = 1
DRAFTS_DIR = "drafts"
MAX_ENTRIES = 64
MAX_BYTES = 32 * 1024 * 1024
# A ZIP can be small and still expand to gigabytes. The largest honest package this
# plugin writes is a plan plus a handful of graphs, so the unpacked total is capped
# separately and every member's compression ratio is checked as well.
MAX_UNCOMPRESSED = 64 * 1024 * 1024
MAX_RATIO = 200
# What a draft may be edited to contain. Everything else on the record is the plugin's.
EDITABLE = ("plan", "numbering", "policy", "title", "description", "defaults", "stitch")


def drafts_dir() -> str:
    path = os.path.join(config.BASE_DIR, DRAFTS_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def draft_path(draft_id: str) -> str:
    return os.path.join(drafts_dir(), "%s.json" % draft_id)


def _safe_name(name: str) -> bool:
    if not name or len(name) > 120:
        return False
    if name.startswith("/") or name.startswith("\\") or ":" in name:
        return False
    parts = name.replace("\\", "/").split("/")
    return all(part not in ("", ".", "..") for part in parts)


def export(record: dict, include_graphs: bool = True) -> bytes:
    """The project as a ZIP. Videos, pictures and paths stay on this machine."""
    plan = []
    for position, step in enumerate(record.get("plan") or [], start=1):
        row = {
            "index": position,
            "prompt": step.get("prompt"),
            "params": step.get("params") or {},
            "seed": step.get("seed"),
            "references": list(step.get("references") or []),
            "startImage": step.get("startImage"),
        }
        # A segment's own name and how it joins the one before it are part of the plan,
        # not decoration; a package that drops them cannot be re-imported as the same
        # project.
        for key in ("name", "stitch", "lora"):
            if step.get(key) is not None:
                row[key] = step.get(key)
        plan.append(row)

    project = {
        "packageVersion": PACKAGE_VERSION,
        "exportedAt": int(__import__("time").time() * 1000),
        "pluginVersion": __import__("h3relay").VERSION,
        "project": {
            "name": (record.get("numbering") or {}).get("prefix"),
            "title": record.get("title"),
            "description": record.get("description"),
            "defaults": record.get("defaults") or {},
            "chainId": record.get("chainId"),
            "templateId": record.get("templateId"),
            "templateHash": record.get("templateHash"),
            "segments": record.get("segments"),
            "numbering": record.get("numbering") or {},
            "policy": record.get("policy") or {},
            "plan": plan,
            "parentChainId": record.get("parentChainId"),
            "parentSegmentIndex": record.get("parentSegmentIndex"),
        },
    }

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("project.json", json.dumps(project, ensure_ascii=False, indent=2))
        if include_graphs:
            for position, step in enumerate(record.get("plan") or [], start=1):
                body = step.get("graph")
                if isinstance(body, dict) and body:
                    bundle.writestr("graphs/%02d.json" % position,
                                    json.dumps(body, ensure_ascii=False))
        bundle.writestr("README.txt",
                        "H3 Relay project package.\n"
                        "Import it in ComfyUI's 连拍 sidebar. Importing creates a draft; "
                        "nothing starts until you submit it.\n"
                        "Videos and reference pictures are not included.\n")
    return buffer.getvalue()


def load(data: bytes) -> tuple[dict, list[str]]:
    """(project, issues). Raises ValueError when the package cannot be trusted at all."""
    if len(data) > MAX_BYTES:
        raise ValueError("the package is larger than %d MB" % (MAX_BYTES // (1024 * 1024)))
    issues = []
    try:
        bundle = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise ValueError("the file is not a ZIP: %s" % error) from error

    members = bundle.infolist()
    if len(members) > MAX_ENTRIES:
        raise ValueError("the package holds %d files; the limit is %d" % (len(members), MAX_ENTRIES))
    total = 0
    for member in members:
        name = member.filename
        if not _safe_name(name):
            raise ValueError("%r is not a safe name inside a package" % name)
        if (member.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError("%r is a symbolic link; packages may not carry them" % name)
        if member.file_size > MAX_BYTES:
            raise ValueError("%r is too large to import" % name)
        total += max(0, int(member.file_size))
        if total > MAX_UNCOMPRESSED:
            raise ValueError("the package unpacks to more than %d MB; it was refused before "
                             "anything was read out of it" % (MAX_UNCOMPRESSED // (1024 * 1024)))
        packed = int(member.compress_size or 0)
        if member.file_size > 1024 * 1024 and (packed <= 0 or member.file_size / packed > MAX_RATIO):
            raise ValueError("%r is compressed far beyond a real project file; refused" % name)

    try:
        raw = bundle.read("project.json")
    except KeyError as error:
        raise ValueError("the package has no project.json") from error
    try:
        project = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("project.json is not valid JSON: %s" % error) from error
    if not isinstance(project, dict):
        raise ValueError("project.json must be an object")
    version = project.get("packageVersion")
    if version != PACKAGE_VERSION:
        raise ValueError("this package is version %r; this plugin reads %d"
                         % (version, PACKAGE_VERSION))
    body = project.get("project")
    if not isinstance(body, dict):
        raise ValueError("project.json has no project object")

    plan = body.get("plan")
    if not isinstance(plan, list) or not plan:
        raise ValueError("the package carries no segments")
    if len(plan) > 48:
        raise ValueError("the package has %d segments; the limit is 48" % len(plan))

    for position, step in enumerate(plan):
        if not isinstance(step, dict):
            raise ValueError("segment %d is not an object" % (position + 1))
        for name in step.get("references") or []:
            if not isinstance(name, str) or graph.outside_input(name):
                issues.append("第 %d 段引用的图片不在本机 input 目录：%s" % (position + 1, name))
        start = step.get("startImage")
        if isinstance(start, str) and start and graph.outside_input(start):
            issues.append("第 %d 段起始图不在本机 input 目录：%s" % (position + 1, start))
        graph_name = "graphs/%02d.json" % (position + 1)
        if graph_name in bundle.namelist():
            try:
                step["graph"] = json.loads(bundle.read(graph_name).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                issues.append("第 %d 段的工作流读不出来，已跳过" % (position + 1))
                continue
            # Checked on arrival, not when the segment's turn comes: a package that
            # would be refused at segment five should say so before it is saved.
            for problem in graph.precheck(step["graph"], position + 1,
                                          step.get("startImage") or None,
                                          graph.transition_of(step)):
                issues.append("第 %d 段：%s" % (position + 1, problem))
    template_id = str(body.get("templateId") or "")
    if template_id and template_id not in templates.BINDINGS:
        issues.append("这个项目用的工作流本机没有：%s" % template_id)
    return {"project": body, "exportedAt": project.get("exportedAt"),
            "pluginVersion": project.get("pluginVersion")}, issues


def as_draft(loaded: dict, draft_id: str) -> dict:
    """Builds the draft record. It is stored under drafts/, never in chains/."""
    body = loaded.get("project") or {}
    numbering = dict(body.get("numbering") or {})
    numbering["prefix"] = (numbering.get("prefix") or "project").strip() or "project"
    record = store.new_record(
        draft_id,
        str(body.get("templateId") or ""),
        str(body.get("templateHash") or ""),
        list(body.get("plan") or []),
        numbering,
        dict(body.get("policy") or {}),
    )
    record["draft"] = True
    record["state"] = "draft"
    record["parentChainId"] = body.get("parentChainId")
    record["parentSegmentIndex"] = body.get("parentSegmentIndex")
    record["importedFrom"] = {"pluginVersion": loaded.get("pluginVersion"),
                              "exportedAt": loaded.get("exportedAt")}
    return record


def save_draft(record: dict) -> dict:
    path = draft_path(record["chainId"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return record


def load_drafts() -> list[dict]:
    out = []
    try:
        names = sorted(os.listdir(drafts_dir()))
    except OSError:
        return []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(drafts_dir(), name), "r", encoding="utf-8") as handle:
                record = json.load(handle)
            if isinstance(record, dict):
                out.append(record)
        except (OSError, ValueError):
            continue
    return out


def get_draft(draft_id: str) -> dict | None:
    return next((item for item in load_drafts() if item.get("chainId") == draft_id), None)


def drop_draft(draft_id: str) -> bool:
    """Moves a draft out of the list. The file is kept under `drafts/.dropped/`.

    This plugin never deletes bytes: a draft is the only copy of an imported project,
    and "removed from the sidebar" must not also mean "gone from the disk".
    """
    source = draft_path(draft_id)
    folder = os.path.join(drafts_dir(), ".dropped")
    try:
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, "%s-%d.json" % (draft_id, int(__import__("time").time())))
        os.replace(source, target)
        return True
    except OSError:
        return False


def copy(record: dict, new_id: str) -> dict:
    """A second project built from the first. Nothing of the original moves."""
    clone = json.loads(json.dumps(record))
    clone["chainId"] = new_id
    clone["state"] = "draft"
    clone["draft"] = True
    clone["createdAt"] = int(__import__("time").time() * 1000)
    clone["updatedAt"] = clone["createdAt"]
    clone["claimed"] = False
    clone["parentChainId"] = record.get("chainId")
    clone["parentSegmentIndex"] = None
    clone["currentSegment"] = 1
    clone.pop("cancelOutcome", None)
    clone["segs"] = [{"index": index + 1, "state": "pending", "promptId": None,
                      "video": None, "videoType": None, "tail": None, "note": None,
                      "attempts": [], "tailVersions": [], "activeTailVersionId": None,
                      "timings": {}, "integrity": None, "stale": False}
                     for index in range(clone.get("segments") or 0)]
    return clone


def branch(record: dict, index: int, new_id: str) -> dict:
    """A new project that starts from an already finished segment's tail."""
    plan = list(record.get("plan") or [])
    if not 1 <= index <= len(plan):
        raise ValueError("segment %d does not exist in this chain" % index)
    if index >= len(plan):
        # The last segment ends the chain: there is nothing after it to continue, and
        # falling back to the whole plan (`plan[:]`) quietly restarted the project from
        # segment 1 while the caller believed it had branched from the end.
        raise ValueError("segment %d is the last one; branching needs a segment after it"
                         % index)
    segs = record.get("segs") or []
    source = next((seg for seg in segs if seg.get("index") == index), None)
    if not source or source.get("state") != "done":
        raise ValueError("segment %d has not finished, so it has no tail to branch from" % index)
    if source.get("stale"):
        # Marked stale means a later re-run invalidated it: its tail frame belongs to a
        # take the record no longer stands behind.
        raise ValueError("segment %d was marked stale by a later re-run; re-run it or "
                         "branch from a segment that is still current" % index)

    from . import tail as tails

    start = tails.path_of(source)
    if not start:
        raise ValueError("segment %d has no tail frame to branch from" % index)

    remaining = plan[index:]
    new_plan = json.loads(json.dumps(remaining))
    if new_plan:
        new_plan[0]["startImage"] = start
    numbering = dict(record.get("numbering") or {})
    numbering["prefix"] = "%s-b" % (numbering.get("prefix") or "project")

    clone = store.new_record(new_id, record.get("templateId") or "",
                             record.get("templateHash") or "", new_plan, numbering,
                             dict(record.get("policy") or {}))
    clone["state"] = "draft"
    clone["draft"] = True
    clone["parentChainId"] = record.get("chainId")
    clone["parentSegmentIndex"] = index
    clone["branchStart"] = {"chainId": record.get("chainId"), "segment": index,
                            "tail": start}
    return clone
