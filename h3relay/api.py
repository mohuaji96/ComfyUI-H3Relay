"""HTTP surface.

No token, by design: ComfyUI has no login, so anything able to reach it can already
queue a workflow of its own. A secret on these routes would only have hidden work
from someone who could already do far more. What still guards the chains is the
plugin's own `enabled` switch and the template allow-list — a chain can only ever
run one of the four built-in graphs, with the tail handed forward.

Every request body is checked field by field, and the refusal names the field and the
segment: "bad_plan" told nobody anything. Bodies are also never trusted to be the
shape they claim — `segments: true` is an int in Python and used to be accepted.
"""

import asyncio
import hashlib
import json
import logging
import os

from aiohttp import web

from . import VERSION, config, frame, graph, runner, store, templates

LOGGER = logging.getLogger("h3relay")
REGISTERED = False
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024
MAX_SEGMENTS = 48
# Bumped whenever the digest covers more than it used to. A record written by an
# older version is recomputed rather than compared, so an upgrade does not turn every
# stored chain into a duplicate clash.
PLAN_DIGEST_VERSION = 2
ACTIONS = ("pause", "resume", "stop")


def _json(payload, status: int = 200):
    return web.json_response(payload, status=status, dumps=lambda item: json.dumps(item, ensure_ascii=False))


def _off(request):
    """The one switch left: the plugin can be turned off in its config file."""
    if not config.enabled():
        return _json({"error": "disabled", "message": "the plugin is switched off in its config file"}, 403)
    return None


def _bad(code: str, message: str, status: int = 400):
    return _json({"error": code, "message": message}, status)


def _legacy_digest(steps: list[dict]) -> str:
    """How 1.2.0 fingerprinted a chain: the per-segment plan, and nothing else."""
    body = json.dumps(steps, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _plan_digest(template_id: str, template_hash: str, steps: list[dict], numbering: dict,
                 policy: dict) -> str:
    """A fingerprint of what the chain will generate, for telling a retry from a clash.

    It has to cover everything that changes the output. 1.2.0 hashed the per-segment
    plan alone, so the same chainId with a different project name, a different template
    or a different timeout came back "duplicate: accepted" while the stored chain was
    going to generate something else.
    """
    body = json.dumps({
        "v": PLAN_DIGEST_VERSION,
        "templateId": template_id,
        "templateHash": template_hash,
        "numbering": numbering,
        "policy": policy,
        "steps": steps,
    }, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _info() -> dict:
    supported = templates.supported()
    return {
        "plugin": "h3-relay",
        "version": VERSION,
        "templates": supported,
        # What the phone is allowed to hand a chain to. `templates` above is still the
        # full list, because the app uses it to compare fingerprints of every template
        # it might submit as a single job.
        "relayTemplates": templates.relay_supported(),
        # How many pictures each relay template really takes — the node's own limit,
        # not how many sockets the template happens to wire. A continuing segment
        # spends its last one on the tail frame, so the phone shows one tile less.
        "refSlots": {template_id: templates.ref_slot_count(template_id)
                     for template_id in templates.relay_supported()},
        "busy": runner.RUNNER.active is not None,
        "queue": [record["chainId"] for record in runner.RUNNER.ordered()
                  if record["state"] in (store.QUEUED, store.RUNNING)],
        "diskFreeBytes": config.disk_free_bytes(),
        "tailBackoffMs": list(frame.BACKOFF_MS),
        "maxEdge": frame.MAX_EDGE,
        "enabled": config.enabled(),
        # Chains whose file exists but cannot be read. Listed, never deleted.
        "unreadable": store.problems(),
        # What the records themselves take, for the sidebar footer.
        "recordsBytes": store.usage_bytes(),
        "planDigestVersion": PLAN_DIGEST_VERSION,
    }


async def info(request):
    try:
        # Inside the loop, on the route every client calls first: the place a chain left
        # unfinished by a restart is picked back up even if startup had no loop to use.
        # A plugin switched off must not start anything.
        if config.enabled():
            runner.RUNNER.resume_once()
        return _json(_info())
    except Exception as error:
        LOGGER.exception("info failed")
        return _json({"error": "internal", "message": str(error)}, 500)


async def health(request):
    """Read-only self-check: what this install can and cannot do right now."""
    warnings = []
    if not config.enabled():
        warnings.append("the plugin is switched off in its config file")
    try:
        frame.ffmpeg()
    except frame.FrameError as error:
        warnings.append("tail frames cannot be cut: %s" % error)
    for label, folder in (("input", config.input_dir()), ("output", config.output_dir())):
        if not folder:
            warnings.append("the %s folder is not known" % label)
        elif not os.path.isdir(folder):
            warnings.append("the %s folder does not exist: %s" % (label, folder))
        elif not os.access(folder, os.W_OK):
            warnings.append("the %s folder is not writable: %s" % (label, folder))
    broken = store.problems()
    if broken:
        warnings.append("%d chain record(s) cannot be read; they are kept, not deleted" % len(broken))
    free = config.disk_free_bytes()
    if 0 <= free < MIN_FREE_BYTES:
        warnings.append("only %.1f GB free on the output drive" % (free / 1024 ** 3))
    return _json({
        "ok": not warnings,
        "version": VERSION,
        "warnings": warnings,
        "unreadable": broken,
        "chains": len(runner.RUNNER.ordered()),
        "active": runner.RUNNER.active,
        "diskFreeBytes": free,
        "recordsBytes": store.usage_bytes(),
        "tailBackoffMs": list(frame.BACKOFF_MS),
        "maxEdge": frame.MAX_EDGE,
        "segmentTimeout": {
            "default": runner.DEFAULT_SEGMENT_TIMEOUT,
            "min": runner.MIN_SEGMENT_TIMEOUT,
            "max": runner.MAX_SEGMENT_TIMEOUT,
        },
    })


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


async def create_chain(request):
    off = _off(request)
    if off:
        return off
    try:
        body = await request.json()
    except Exception:
        return _bad("bad_json", "the body is not JSON")
    if not isinstance(body, dict):
        return _bad("bad_body", "the body must be a JSON object")

    chain_id = body.get("chainId")
    if not isinstance(chain_id, str) or not store.valid_id(chain_id):
        return _bad("bad_chain_id", "chainId must be 1-64 characters: letters, digits, _ . -")

    template_id = body.get("templateId") or ""
    if not isinstance(template_id, str):
        return _bad("bad_template", "templateId must be a string")
    # Filled in below only when the chain leans on a bundled template. A caller that brings
    # its own graphs has no digest to compare, and the record is still written with one.
    expected = ""

    segments = body.get("segments")
    plan = body.get("plan")
    if not _is_int(segments) or not 1 <= segments <= MAX_SEGMENTS:
        return _bad("bad_segments", "segments must be a whole number from 1 to %d" % MAX_SEGMENTS)
    if not isinstance(plan, list) or len(plan) != segments:
        return _bad("bad_plan", "plan must hold one entry per segment (%d), got %s"
                    % (segments, len(plan) if isinstance(plan, list) else type(plan).__name__))

    policy = body.get("policy")
    if policy is None:
        policy = {}
    if not isinstance(policy, dict):
        return _bad("bad_policy", "policy must be an object")
    timeout = policy.get("segmentTimeoutSec")
    if timeout is not None:
        if not _is_number(timeout) or timeout <= 0 or timeout != timeout:
            return _bad("bad_policy", "policy.segmentTimeoutSec must be a positive number of seconds")
        if not runner.MIN_SEGMENT_TIMEOUT <= float(timeout) <= runner.MAX_SEGMENT_TIMEOUT:
            return _bad("bad_policy", "policy.segmentTimeoutSec must be between %d and %d seconds"
                        % (runner.MIN_SEGMENT_TIMEOUT, runner.MAX_SEGMENT_TIMEOUT))

    numbering = body.get("numbering") or {}
    if not isinstance(numbering, dict):
        return _bad("bad_numbering", "numbering must be an object")
    raw_prefix = numbering.get("prefix")
    if raw_prefix is not None and not isinstance(raw_prefix, str):
        return _bad("bad_numbering", "numbering.prefix must be a string")

    # Every segment carries its own wording, size, steps, seed and pictures. That is
    # how the phone queues them — a segment remembers the settings it was added with —
    # so the chain must not flatten them onto one set.
    steps = []
    for position, item in enumerate(plan):
        number = position + 1
        if not isinstance(item, dict):
            return _bad("bad_plan", "segment %d is not an object" % number)
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _bad("bad_plan", "segment %d has no prompt" % number)
        params = item.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _bad("bad_plan", "segment %d params is not an object" % number)
        for key in ("width", "height", "steps", "fps", "multiple"):
            if key in params and params[key] is not None and not _is_number(params[key]):
                return _bad("bad_plan", "segment %d params.%s is not a number" % (number, key))
        if "seconds" in params and params["seconds"] is not None and not _is_number(params["seconds"]):
            return _bad("bad_plan", "segment %d params.seconds is not a number" % number)
        seed = item.get("seed")
        if seed is not None and not _is_int(seed):
            return _bad("bad_plan", "segment %d seed is not a whole number" % number)
        raw_references = item.get("references")
        if raw_references is None:
            raw_references = []
        if not isinstance(raw_references, list):
            return _bad("bad_plan", "segment %d references is not a list" % number)
        for picture in raw_references:
            if not isinstance(picture, str):
                return _bad("bad_plan", "segment %d references holds a %s; picture names are strings"
                            % (number, type(picture).__name__))
        references = [name for name in raw_references if name]
        start_image = item.get("startImage")
        if start_image is not None and not isinstance(start_image, str):
            return _bad("bad_plan", "segment %d startImage is not a string" % number)
        # A caller-built workflow: the phone renders each segment itself so its model,
        # LoRA stack and advanced scalars survive the trip. Its pictures are already
        # baked into that graph, so the list is informational and the checks below
        # do not apply to it.
        body_graph = item.get("graph")
        if body_graph is not None and not isinstance(body_graph, dict):
            return _bad("bad_plan", "segment %d graph is not an object" % number)
        for picture in ([] if body_graph else references):
            reason = graph.outside_input(picture)
            if reason:
                return _bad("reference_missing", "segment %d: %s" % (number, reason))
        # A caller-built graph is checked here, at acceptance, not when its turn comes:
        # a graph that will be refused at segment five must not cost four segments first.
        if body_graph:
            problems = graph.precheck(body_graph, number)
            if problems:
                return _bad("graph_broken", "segment %d: %s" % (number, "; ".join(problems)))
        steps.append({
            "prompt": prompt,
            "params": params,
            "references": references,
            "seed": seed,
            "startImage": start_image or None,
            "graph": body_graph or None,
        })

    digest = _plan_digest(template_id, str(body.get("templateHash") or ""), steps, numbering, policy)

    # The same chain sent twice is one chain. Answered here, after the plan is read, so
    # the reply carries the same project, segment count and queue place the first call
    # got — a client that lost the first answer must be able to carry on from this one.
    existing = runner.RUNNER.get(chain_id)
    if existing:
        stored = existing.get("planHash")
        if existing.get("planHashVersion") == PLAN_DIGEST_VERSION:
            same = bool(stored) and stored == digest
        else:
            # A 1.2.0 record only ever hashed the per-segment plan, and the project name
            # it kept is the one *after* de-duplication (`proj-2`), not the one the phone
            # sent. Comparing on the old formula is the only honest test; a match
            # upgrades the record to the new one.
            legacy = _legacy_digest(existing.get("plan") or [])
            same = bool(stored) and stored == legacy
            if same:
                existing["planHash"] = digest
                existing["planHashVersion"] = PLAN_DIGEST_VERSION
                runner.RUNNER._save(existing)
        if not same:
            return _json({"error": "duplicate_mismatch",
                          "message": "chainId %s is already used by a different plan" % chain_id}, 409)
        return _json({"accepted": True, "chainId": chain_id, "duplicate": True,
                      "templates": existing.get("templateHash") or "",
                      "project": store._chain_name(existing),
                      "segments": existing.get("segments") or len(steps),
                      "queuePosition": _position(chain_id)})

    # A caller that renders every segment itself needs nothing from the bundled
    # templates: its graphs already carry the model, the LoRA stack and the pictures,
    # and the tail goes into its own placeholder. Only a chain that leans on the
    # built-in templates has to be checked against them.
    graph_only = all(step.get("graph") for step in steps)
    if not graph_only:
        if template_id not in templates.BINDINGS:
            return _json({"error": "template_unknown",
                          "message": "this plugin only runs the built-in H3 templates"}, 409)
        # Built in, but no continuation mode: 连拍 continues from the previous tail, and
        # only the reference-to-video templates have a slot to put that tail into. Refuse
        # here rather than let a caller invent a chain the app itself cannot produce.
        if not templates.relay_capable(template_id):
            return _json({"error": "template_no_relay",
                          "message": "this template has no continuation mode; only the "
                                     "reference-to-video templates can run a chain",
                          "relayTemplates": list(templates.relay_supported())}, 409)
        problems = templates.check(template_id)
        if problems:
            return _json({"error": "template_broken", "message": "; ".join(problems)}, 409)
        expected = templates.digest(template_id)
        given = str(body.get("templateHash") or "")
        if given and given != expected:
            return _json({"error": "template_mismatch", "need": expected, "have": given}, 409)

    family = templates.BINDINGS[template_id]["family"] if template_id in templates.BINDINGS else None
    # A segment that brought its own graph places its pictures itself, so the ceilings
    # this plugin knows about the bundled template say nothing about it.
    if family == "refs" and not steps[0]["graph"] and not steps[0]["references"]:
        return _bad("bad_references", "the first segment needs at least one reference picture")
    if family == "refs":
        # The tail frame is always the last picture of its segment. A segment that
        # continues from the previous one must therefore leave one slot free for it —
        # refused here, because finding out mid-chain costs a whole generated segment.
        slots = templates.ref_slot_count(template_id)
        for position, step in enumerate(steps):
            if step.get("graph"):
                continue
            needs = len(step["references"]) + (1 if position > 0 else 0)
            if needs > slots:
                return _json({
                    "error": "too_many_references",
                    "message": "segment %d would carry %d pictures but this template holds %d; "
                               "the last picture of a continuing segment is always the previous "
                               "segment's final frame" % (position + 1, needs, slots),
                    "slots": slots,
                }, 400)
    if family in ("frames", "guide"):
        opening = steps[0]["startImage"]
        if opening:
            reason = graph.outside_input(opening)
            if reason:
                return _bad("start_missing", reason)

    free = config.disk_free_bytes()
    if free >= 0 and free < MIN_FREE_BYTES:
        return _json({"error": "disk_full",
                      "message": "only %.1f GB free on the output drive" % (free / 1024 ** 3)}, 409)

    # The project name is the chain's identity: the same word settles what the files are
    # called, what the sidebar shows and what the gallery groups by. It is required, and
    # the segment number (`_01`, `_02`) is always added — a chain whose files cannot be
    # told apart is a chain that cannot be handed back.
    project = str(numbering.get("prefix") or "").strip()
    if not project:
        return _bad("bad_project", "this chain needs a project name")
    numbering["prefix"] = _unique_prefix(project)
    numbering["auto"] = True

    record = store.new_record(
        chain_id, template_id, expected, steps, numbering, policy,
    )
    record["planHash"] = digest
    record["planHashVersion"] = PLAN_DIGEST_VERSION
    try:
        runner.RUNNER.add(record)
    except Exception as error:
        # Nothing reached the disk, so nothing may start: a chain the loop runs without
        # a record would vanish on restart while the phone keeps polling its id.
        LOGGER.exception("could not store chain %s", chain_id)
        return _json({"error": "store_failed",
                      "message": "the chain could not be written to disk: %s" % error}, 500)
    runner.RUNNER.ensure_started()
    LOGGER.info("chain %s accepted: %s x%d", chain_id, template_id, segments)
    return _json({"accepted": True, "chainId": chain_id, "templates": expected,
                  "project": numbering["prefix"], "segments": len(steps),
                  "queuePosition": _position(chain_id)})


def _unique_prefix(raw: str) -> str:
    """The project name, or the first free `name-2`, `name-3`… after it.

    A reused name would put two chains under one label: the sidebar, the files and the
    gallery would all treat them as the same project. The suffix keeps them apart
    without asking the user to invent a new name.
    """
    taken = {store._chain_name(record) for record in runner.RUNNER.ordered()}
    base = graph.sanitize(raw) or "h3"
    if base not in taken:
        return base
    for index in range(2, 1000):
        candidate = "%s-%d" % (base, index)
        if candidate not in taken:
            return candidate
    return base


def _position(chain_id: str) -> int:
    ahead = 0
    for record in runner.RUNNER.ordered():
        if record["chainId"] == chain_id:
            return ahead
        if record["state"] in (store.QUEUED, store.RUNNING):
            ahead += 1
    return ahead


async def chain_status(request):
    off = _off(request)
    if off:
        return off
    record = runner.RUNNER.get(request.match_info.get("chain_id", ""))
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    # The one route that carries the rows: a caller that asked for this chain by id
    # wants its segments, while the list route must not ship fifty of them.
    return _json(store.summary(record, with_segments=True))


async def chain_list(request):
    off = _off(request)
    if off:
        return off
    try:
        limit = int(request.query.get("limit") or 50)
        offset = int(request.query.get("offset") or 0)
    except ValueError:
        return _bad("bad_page", "limit and offset must be whole numbers")
    limit = max(1, min(200, limit))
    offset = max(0, offset)
    records = runner.RUNNER.ordered()
    page = records[offset:offset + limit]
    return _json({
        "chains": [store.summary(record) for record in page],
        "total": len(records),
        "offset": offset,
        "limit": limit,
        "more": offset + len(page) < len(records),
        "unreadable": store.problems(),
    })


async def _cancel_flag(request) -> tuple[bool, object]:
    """(cancelCurrent, error response). The flag is a strict boolean, not "truthy"."""
    if request.can_read_body and request.content_length:
        try:
            body = await request.json()
        except Exception:
            return False, _bad("bad_json", "the body is not JSON")
        if body is None:
            return False, None
        if not isinstance(body, dict):
            return False, _bad("bad_body", "the body must be a JSON object")
        value = body.get("cancelCurrent")
        if value is None:
            return False, None
        if not isinstance(value, bool):
            return False, _bad("bad_cancel", "cancelCurrent must be true or false")
        return value, None
    return False, None


async def _control(request, action: str):
    if action not in ACTIONS:
        return _bad("unsupported_action",
                    "unknown action %r; the plugin understands %s" % (action, ", ".join(ACTIONS)))
    chain_id = request.match_info.get("chain_id", "")
    cancel = False
    if action == "stop":
        cancel, error = await _cancel_flag(request)
        if error is not None:
            return error
    if action == "pause":
        record = runner.RUNNER.pause(chain_id)
    elif action == "resume":
        record = runner.RUNNER.resume(chain_id)
    else:
        record = runner.RUNNER.stop(chain_id, cancel)
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    runner.RUNNER.ensure_started()
    return _json(store.summary(record))


async def chain_control(request):
    off = _off(request)
    if off:
        return off
    return await _control(request, request.match_info.get("action"))


async def chain_results(request):
    off = _off(request)
    if off:
        return off
    payload = runner.RUNNER.results(request.match_info.get("chain_id", ""))
    if payload is None:
        return _json({"error": "unknown_chain"}, 404)
    return _json(payload)


async def chain_claimed(request):
    off = _off(request)
    if off:
        return off
    record = runner.RUNNER.claim(request.match_info.get("chain_id", ""))
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    return _json({"chainId": record["chainId"], "claimed": True})


async def chain_delete(request):
    """Deletes one chain's record, after the user asked for it in the sidebar.

    `?outputs=1` also removes that chain's own videos. Only files that resolve inside
    ComfyUI's output folder are touched, and a running chain is refused: its record is
    the only place that says what is on the card.
    """
    off = _off(request)
    if off:
        return off
    chain_id = request.match_info.get("chain_id", "")
    outputs = str(request.query.get("outputs") or "").lower() in ("1", "true", "yes")
    outcome = runner.RUNNER.forget(chain_id, outputs)
    if outcome.get("reason") == "unknown_chain":
        return _json({"error": "unknown_chain"}, 404)
    if not outcome.get("removed"):
        reason = outcome.get("reason")
        if reason == "still_running":
            return _json({"error": "still_running",
                          "message": "this chain is still queued or running; stop it first"}, 409)
        return _json({"error": "delete_failed", "message": outcome.get("message") or reason}, 500)
    return _json({"chainId": chain_id, "removed": True,
                  "files": outcome.get("files") or [], "skipped": outcome.get("skipped") or []})


def register_routes() -> None:
    global REGISTERED
    if REGISTERED:
        return
    from server import PromptServer  # type: ignore

    routes = PromptServer.instance.routes
    routes.get("/h3relay/info")(info)
    routes.get("/h3relay/health")(health)
    routes.get("/h3relay/chains")(chain_list)
    routes.post("/h3relay/chain")(create_chain)
    routes.get("/h3relay/chain/{chain_id}")(chain_status)
    routes.delete("/h3relay/chain/{chain_id}")(chain_delete)
    routes.get("/h3relay/chain/{chain_id}/results")(chain_results)
    routes.post("/h3relay/chain/{chain_id}/claimed")(chain_claimed)
    routes.post("/h3relay/chain/{chain_id}/{action}")(chain_control)
    REGISTERED = True
    runner.RUNNER.load()
    # Chains recorded as unfinished were driving nothing while ComfyUI was down. Resumed
    # a few seconds after startup when there is already a loop, and otherwise on the first
    # request (see `resume_once`): the routes are registered during import, which is
    # earlier than the loop ComfyUI will run them on.
    loop = None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = getattr(PromptServer.instance, "loop", None)
    if loop is not None:
        loop.call_later(5.0, _startup_resume)
    else:
        LOGGER.info("no loop at startup; the first request will resume unfinished chains")


def _startup_resume() -> None:
    if not config.enabled():
        LOGGER.info("plugin disabled; unfinished chains are left alone")
        return
    runner.RUNNER.resume_once()

