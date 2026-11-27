"""HTTP surface.

No token, by design: ComfyUI has no login, so anything able to reach it can already
queue a workflow of its own. A secret on these routes would only have hidden work
from someone who could already do far more. What still guards the chains is the
plugin's own `enabled` switch and the template allow-list — a chain can only ever
run one of the four built-in graphs, with the tail handed forward.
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


def _json(payload, status: int = 200):
    return web.json_response(payload, status=status, dumps=lambda item: json.dumps(item, ensure_ascii=False))


def _off(request):
    """The one switch left: the plugin can be turned off in its config file."""
    if not config.enabled():
        return _json({"error": "disabled", "message": "the plugin is switched off in its config file"}, 403)
    return None


def _plan_digest(steps: list[dict]) -> str:
    """A fingerprint of what the chain will generate, for telling a retry from a clash."""
    body = json.dumps(steps, ensure_ascii=False, sort_keys=True).encode("utf-8")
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
    }


async def info(request):
    try:
        # Inside the loop, on the route every client calls first: the place a chain left
        # unfinished by a restart is picked back up even if startup had no loop to use.
        runner.RUNNER.resume_once()
        return _json(_info())
    except Exception as error:
        LOGGER.exception("info failed")
        return _json({"error": "internal", "message": str(error)}, 500)


async def create_chain(request):
    off = _off(request)
    if off:
        return off
    try:
        body = await request.json()
    except Exception:
        return _json({"error": "bad_json"}, 400)

    chain_id = str(body.get("chainId") or "")
    if not store.valid_id(chain_id):
        return _json({"error": "bad_chain_id", "message": "chainId must be 1-64 safe characters"}, 400)

    template_id = str(body.get("templateId") or "")
    # Filled in below only when the chain leans on a bundled template. A caller that brings
    # its own graphs has no digest to compare, and the record is still written with one.
    expected = ""

    segments = body.get("segments")
    plan = body.get("plan")
    if not isinstance(segments, int) or not 1 <= segments <= MAX_SEGMENTS:
        return _json({"error": "bad_segments", "message": "segments must be 1-%d" % MAX_SEGMENTS}, 400)
    if not isinstance(plan, list) or len(plan) != segments:
        return _json({"error": "bad_plan",
                      "message": "one entry in plan per segment is required"}, 400)

    # Every segment carries its own wording, size, steps, seed and pictures. That is
    # how the phone queues them — a segment remembers the settings it was added with —
    # so the chain must not flatten them onto one set.
    steps = []
    for position, item in enumerate(plan):
        number = position + 1
        if not isinstance(item, dict):
            return _json({"error": "bad_plan", "message": "segment %d is not an object" % number}, 400)
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _json({"error": "bad_plan", "message": "segment %d has no prompt" % number}, 400)
        params = item.get("params") or {}
        if not isinstance(params, dict):
            return _json({"error": "bad_plan", "message": "segment %d params is not an object" % number}, 400)
        seed = item.get("seed")
        if seed is not None and not isinstance(seed, int):
            return _json({"error": "bad_plan",
                          "message": "segment %d seed is not a whole number" % number}, 400)
        references = [str(name) for name in (item.get("references") or []) if name]
        # A caller-built workflow: the phone renders each segment itself so its model,
        # LoRA stack and advanced scalars survive the trip. Its pictures are already
        # baked into that graph, so the list is informational and the checks below
        # do not apply to it.
        body_graph = item.get("graph")
        if body_graph is not None and not isinstance(body_graph, dict):
            return _json({"error": "bad_plan",
                          "message": "segment %d graph is not an object" % number}, 400)
        for picture in ([] if body_graph else references):
            if not _in_input(picture):
                return _json({"error": "reference_missing",
                              "message": "%s is not in the server's input folder" % picture}, 400)
        # A caller-built graph is checked here, at acceptance, not when its turn comes:
        # a graph that will be refused at segment five must not cost four segments first.
        if body_graph:
            problems = graph.precheck(body_graph, number)
            if problems:
                return _json({"error": "graph_broken",
                              "message": "segment %d: %s" % (number, "; ".join(problems))}, 400)
        steps.append({
            "prompt": prompt,
            "params": params,
            "references": references,
            "seed": seed,
            "startImage": str(item.get("startImage") or "") or None,
            "graph": body_graph or None,
        })

    # The same chain sent twice is one chain. Answered here, after the plan is read, so
    # the reply carries the same project, segment count and queue place the first call
    # got — a client that lost the first answer must be able to carry on from this one.
    existing = runner.RUNNER.get(chain_id)
    if existing:
        if existing.get("planHash") and existing["planHash"] != _plan_digest(steps):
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
        return _json({"error": "bad_references",
                      "message": "the first segment needs at least one reference picture"}, 400)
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
        if opening and not _in_input(opening):
            return _json({"error": "start_missing",
                          "message": "%s is not in the server's input folder" % opening}, 400)

    free = config.disk_free_bytes()
    if free >= 0 and free < MIN_FREE_BYTES:
        return _json({"error": "disk_full",
                      "message": "only %.1f GB free on the output drive" % (free / 1024 ** 3)}, 409)

    numbering = body.get("numbering") or {}
    if not isinstance(numbering, dict):
        return _json({"error": "bad_numbering", "message": "numbering must be an object"}, 400)
    # The project name is the chain's identity: the same word settles what the files are
    # called, what the sidebar shows and what the gallery groups by. It is required, and
    # the segment number (`_01`, `_02`) is always added — a chain whose files cannot be
    # told apart is a chain that cannot be handed back.
    project = str(numbering.get("prefix") or "").strip()
    if not project:
        return _json({"error": "bad_project", "message": "this chain needs a project name"}, 400)
    numbering["prefix"] = _unique_prefix(project)
    numbering["auto"] = True

    record = store.new_record(
        chain_id, template_id, expected, steps, numbering, body.get("policy") or {},
    )
    record["planHash"] = _plan_digest(steps)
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


def _in_input(name: str) -> bool:
    folder = config.input_dir()
    if not folder or not name:
        return False
    return os.path.exists(os.path.join(folder, name.replace("\\", "/")))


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
        return _json({"error": "bad_page", "message": "limit and offset must be whole numbers"}, 400)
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
    })


async def _control(request, action: str):
    chain_id = request.match_info.get("chain_id", "")
    cancel = False
    if require_body_actions(action):
        try:
            body = await request.json()
            cancel = bool(body.get("cancelCurrent"))
        except Exception:
            cancel = False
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


def require_body_actions(action: str) -> bool:
    return action in ("stop",)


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


def register_routes() -> None:
    global REGISTERED
    if REGISTERED:
        return
    from server import PromptServer  # type: ignore

    routes = PromptServer.instance.routes
    routes.get("/h3relay/info")(info)
    routes.get("/h3relay/chains")(chain_list)
    routes.post("/h3relay/chain")(create_chain)
    routes.get("/h3relay/chain/{chain_id}")(chain_status)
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
        loop.call_later(5.0, runner.RUNNER.resume_once)
    else:
        LOGGER.info("no loop at startup; the first request will resume unfinished chains")
