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
import math
import os
import uuid

from aiohttp import web

from . import VERSION, config, diagnostics, frame, graph, history, integrity
from . import system as system_info
from . import projects, runner, scheduler, store, stream, templates
from . import tail as tails
from . import events as events_module

LOGGER = logging.getLogger("h3relay")
REGISTERED = False
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024
MAX_SEGMENTS = 48
# Bumped whenever the digest covers more than it used to. A record written by an
# older version is recomputed rather than compared, so an upgrade does not turn every
# stored chain into a duplicate clash.
PLAN_DIGEST_VERSION = 2
ACTIONS = ("pause", "resume", "stop", "priority")
# What this build can do, for clients that would otherwise guess from the version
# string. Additive only: a name here means the route or field behind it exists.
CAPABILITIES = (
    "segmentRetry",
    "tailReextract",
    "manualTail",
    "integrityCheck",
    "projectImportExport",
    "queuePriority",
    "eventStream",
    "historyFilter",
    "archive",
    "diagnostics",
    "healthDetail",
    "draftEdit",
    "draftSubmit",
    "projectCopy",
    "retryModes",
    "eventReplay",
    # A segment may bring its own opening picture instead of continuing from the
    # previous one, and the chain says which of the three it wants.
    "transitionModes",
    # Summary carries the current promptId so the client can map live websocket events
    # (progress, preview) back to the chain.
    "promptIdInSummary",
    # /h3relay/info no longer walks the chains folder on every poll, so a footer number
    # may lag a few seconds behind a delete. Anything that deletes and then reads it
    # back in the same breath should know that.
    "cachedUsage",
    # /h3relay/system answers RAM and per-GPU readings for the phone's status panel.
    "systemStats",
    # A segment no longer loses its place to the queue's clock: `policy.queueTimeoutSec`
    # bounds the wait, the segment timeout bounds the generating, and the summary says
    # which of the two the time went into (`spot`, `queuedSec`, `runningSec`).
    "splitTimers",
    # `numbering` may carry seriesId/series/chapterId/chapter, and `folder` may name up
    # to three levels (series/chapter/project) instead of one (1.3.17).
    "seriesFolders",
)
# Parameter ranges. A caller that sends 0 or a negative width used to reach ComfyUI and
# fail there, after a queue slot had already been spent on it.
PARAM_RANGES = {
    "width": (16, 8192),
    "height": (16, 8192),
    "steps": (1, 200),
    "fps": (1, 240),
    "multiple": (1, 64),
    "seconds": (0.1, 600.0),
}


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


# What a 1.2.0 record wrote into each segment's plan. A newer request can carry fields
# that record never had — the transition mode, the caller's own graph — and those cannot
# be compared at all, which is different from comparing them and finding a difference.
LEGACY_PLAN_KEYS = ("prompt", "params", "references", "seed", "startImage")


def _legacy_plan_differs(recorded: list, incoming: list) -> str | None:
    """The first field that proves the two plans differ, or None when they agree.

    A 1.2.0 record was upgraded by checking that it matched *itself*: the stored digest
    against the stored plan. The request was never part of that test, so the same
    chainId with a rewritten prompt answered "duplicate" and kept the old chain. This
    compares the request to the record, one segment and one field at a time.
    """
    if len(recorded) != len(incoming):
        return "the stored chain has %d segments and this request has %d" % (
            len(recorded), len(incoming))
    for position, (old, new) in enumerate(zip(recorded, incoming), 1):
        if not isinstance(old, dict):
            return "segment %d of the stored chain is unreadable" % position
        if new.get("graph") and not old.get("graph"):
            return "segment %d is rendered by this caller and the stored chain cannot " \
                   "show what it was rendered from" % position
        for key in LEGACY_PLAN_KEYS:
            mine = new.get(key)
            if key not in old:
                if mine:
                    return "segment %d's %s was never recorded by the stored chain" % (
                        position, key)
                continue
            if old.get(key) != mine:
                return "segment %d's %s is not what the stored chain holds" % (position, key)
    return None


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


def events_seq() -> int:
    """The newest event sequence number this process has published."""
    return int(stream.last_seq() or 0)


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
        # The same order the loop will actually pick from. Listing it by creation time
        # made the panel's queue promise something the scheduler had already reordered.
        "queue": [record["chainId"] for record in runner.RUNNER.launch_order()
                  if record["state"] in (store.QUEUED, store.RUNNING)
                  and not record.get("archived")],
        "diskFreeBytes": config.disk_free_bytes(),
        "tailBackoffMs": list(frame.BACKOFF_MS),
        "maxEdge": frame.MAX_EDGE,
        "enabled": config.enabled(),
        # Chains whose file exists but cannot be read. Listed, never deleted.
        "unreadable": store.problems(),
        # What the records themselves take, for the sidebar footer.
        "recordsBytes": store.usage_bytes(),
        "planDigestVersion": PLAN_DIGEST_VERSION,
        # The list a client should test against instead of comparing version strings:
        # a feature is available exactly when it is named here.
        "capabilities": list(CAPABILITIES),
        "schemaVersion": store.SCHEMA_VERSION,
        "recordsError": runner.RUNNER.load_error(),
        "scheduler": scheduler.snapshot(runner.RUNNER.records.values(),
                                       runner.RUNNER.active),
        "subscribers": stream.subscribers(),
        "eventSeq": events_seq(),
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
    records = runner.RUNNER.ordered()
    needs_review = sum(1 for record in records if record.get("needsReview"))
    storage_failed = sum(1 for record in records if record.get("storageFailed"))
    unknown = sum(1 for record in records for seg in record.get("segs") or []
                  if seg.get("state") == "unknown")
    waiting = sum(1 for record in records
                  if record.get("state") in (store.QUEUED, store.PAUSED))
    if needs_review:
        warnings.append("%d chain(s) are waiting for a person (needsReview)" % needs_review)
    if storage_failed:
        warnings.append("%d chain(s) could not be recorded and are protected" % storage_failed)
    if unknown:
        warnings.append("%d segment(s) have an unknown outcome" % unknown)
    # Read-only probes: they answer "can this install see the queue at all", and never
    # trigger recovery or touch a chain.
    queue_readable = True
    history_readable = True
    try:
        runner._queue().get_current_queue_volatile()
    except Exception:
        queue_readable = False
        warnings.append("ComfyUI's queue cannot be read from here")
    try:
        runner._queue().get_history()
    except Exception:
        history_readable = False
        warnings.append("ComfyUI's history cannot be read from here")
    probe_tools = integrity.tools()
    if not probe_tools.get("ffprobe") and not probe_tools.get("ffmpeg"):
        warnings.append("neither ffprobe nor ffmpeg was found; produced files stay unchecked")
    return _json({
        "ok": not warnings,
        "version": VERSION,
        "warnings": warnings,
        "unreadable": broken,
        "chains": len(records),
        "waiting": waiting,
        "needsReview": needs_review,
        "storageFailed": storage_failed,
        "unknownSegments": unknown,
        "queueReadable": queue_readable,
        "historyReadable": history_readable,
        "tools": probe_tools,
        "lastStorageError": runner.RUNNER.load_error(),
        "active": runner.RUNNER.active,
        "diskFreeBytes": free,
        "recordsBytes": store.usage_bytes(),
        "tailBackoffMs": list(frame.BACKOFF_MS),
        "maxEdge": frame.MAX_EDGE,
        "segmentTimeout": {
            "default": runner.DEFAULT_SEGMENT_TIMEOUT,
            "min": runner.MIN_SEGMENT_TIMEOUT,
            "max": runner.MAX_SEGMENT_TIMEOUT,
            # Counted against generating time alone; queueing has its own limit.
            "runningOnly": True,
        },
        "queueTimeout": {
            "default": runner.DEFAULT_QUEUE_TIMEOUT,
            "max": runner.MAX_QUEUE_TIMEOUT,
            # 0 asks for no limit at all.
            "unlimited": 0,
        },
    })


async def system(request):
    """RAM and per-GPU readings for the phone's status panel.

    Read-only and cheap: the sampler caches for a second and a half, so a panel held
    open at the default five-second poll costs one NVML read per poll and nothing
    else. Anything this machine cannot measure is simply absent from the answer —
    a missing field draws no row, and no row is better than a zero that reads as idle.
    """
    try:
        return _json(dict(system_info.sample(), version=VERSION))
    except Exception as error:
        LOGGER.exception("system readings failed")
        return _json({"error": "internal", "message": str(error)}, 500)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    """A finite real number. NaN and Infinity are numbers to `isinstance` and to nothing else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        # int too large for a double: `float(10 ** 400)` raises, and it raised out of
        # the route, past the caller's own try block.
        return False


def _policy_problem(policy) -> str | None:
    """Why this policy is unusable, or None.

    Two clocks, so two fields: how long a segment may *generate*, and how long it may
    wait for the card to be free. A queue limit of 0 is the phone's 「不限制」.
    """
    if not isinstance(policy, dict):
        return "policy must be an object"
    timeout = policy.get("segmentTimeoutSec")
    if timeout is not None:
        if not _is_number(timeout) or timeout <= 0:
            return "policy.segmentTimeoutSec must be a positive number of seconds"
        if not runner.MIN_SEGMENT_TIMEOUT <= float(timeout) <= runner.MAX_SEGMENT_TIMEOUT:
            return "policy.segmentTimeoutSec must be between %d and %d seconds" % (
                runner.MIN_SEGMENT_TIMEOUT, runner.MAX_SEGMENT_TIMEOUT)
    queue = policy.get("queueTimeoutSec")
    if queue is not None:
        if not _is_number(queue):
            return "policy.queueTimeoutSec must be a number of seconds (0 means no limit)"
        if float(queue) < 0:
            return "policy.queueTimeoutSec must be 0 (no limit) or a positive number of seconds"
        if 0 < float(queue) < 60:
            return "policy.queueTimeoutSec must be 0 or at least 60 seconds"
        if float(queue) > runner.MAX_QUEUE_TIMEOUT:
            return "policy.queueTimeoutSec must be 0 or at most %d seconds" % int(
                runner.MAX_QUEUE_TIMEOUT)
    return None


def _checked_number(value, key: str) -> str | None:
    """Why this parameter is unusable, or None. Ranges are the node's, not the phone's."""
    if not _is_number(value):
        return "is not a finite number"
    low, high = PARAM_RANGES[key]
    if not low <= float(value) <= high:
        return "must be between %s and %s" % (low, high)
    return None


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
    problem = _policy_problem(policy)
    if problem:
        return _bad("bad_policy", problem)

    # The phone's WebSocket id. ComfyUI sends every per-prompt event — including the
    # preview node's frames — only to the socket named here, so a chain submitted under
    # the plugin's own name runs with nobody watching. Optional: an older phone sends
    # none and gets exactly the old behaviour.
    notify_client = body.get("notifyClientId")
    if notify_client is not None and not isinstance(notify_client, str):
        return _bad("bad_notify_client", "notifyClientId must be a string")
    notify_client = (notify_client or "").strip()[:256] or None

    numbering = body.get("numbering") or {}
    if not isinstance(numbering, dict):
        return _bad("bad_numbering", "numbering must be an object")
    raw_prefix = numbering.get("prefix")
    if raw_prefix is not None and not isinstance(raw_prefix, str):
        return _bad("bad_numbering", "numbering.prefix must be a string")
    # Where the chain sits in the phone's series/chapter tree (1.3.17). All optional:
    # an older phone sends none and the chain stays one folder under output/.
    for key in ("seriesId", "series", "chapterId", "chapter"):
        value = numbering.get(key)
        if value is not None and not isinstance(value, str):
            return _bad("bad_numbering", "numbering.%s must be a string" % key)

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
        for key in PARAM_RANGES:
            if key not in params or params[key] is None:
                continue
            reason = _checked_number(params[key], key)
            if reason:
                return _bad("bad_plan", "segment %d params.%s %s" % (number, key, reason))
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
        transition = graph.transition_of(item)
        if params.get("transition") is not None and params.get("transition") not in graph.TRANSITIONS:
            return _bad("bad_plan", "segment %d params.transition must be one of %s"
                        % (number, ", ".join(graph.TRANSITIONS)))
        for picture in ([] if body_graph else references):
            reason = graph.outside_input(picture)
            if reason:
                return _bad("reference_missing", "segment %d: %s" % (number, reason))
        # A caller-built graph is checked here, at acceptance, not when its turn comes:
        # a graph that will be refused at segment five must not cost four segments first.
        if body_graph:
            problems = graph.precheck(body_graph, number, start_image or None, transition)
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
        legacy = False
        if existing.get("planHashVersion") == PLAN_DIGEST_VERSION:
            same = bool(stored) and stored == digest
            why = None if same else "the stored plan hash is not the hash of this plan"
        else:
            # A 1.2.0 record hashed the per-segment plan alone. Two separate questions,
            # because a legacy record can only answer them one at a time:
            #   1. does the stored digest match the stored plan? (the record is intact)
            #   2. does this request match the stored plan? (it is the same chain)
            # Only the first was asked before, and its answer was reported as the second.
            intact = bool(stored) and stored == _legacy_digest(existing.get("plan") or [])
            legacy = intact
            if not intact:
                same = False
                why = "the stored chain's plan hash does not match its own plan"
            else:
                why = _legacy_plan_differs(existing.get("plan") or [], steps)
                same = why is None
            if same:
                # Upgrade by hashing what the record itself holds — never by copying the
                # request's digest over it. That copy is what made two different plans
                # compare equal forever afterwards.
                previous = (existing.get("planHash"), existing.get("planHashVersion"))
                existing["planHash"] = _plan_digest(
                    existing.get("templateId") or "",
                    existing.get("templateHash") or "",
                    existing.get("plan") or [],
                    existing.get("numbering") or {},
                    existing.get("policy") or {},
                )
                existing["planHashVersion"] = PLAN_DIGEST_VERSION
                try:
                    runner.RUNNER.require(existing)
                except runner.StorageUnavailable:
                    # Not on disk means not upgraded: the next call has to run the same
                    # comparison again rather than trust a hash nobody wrote down.
                    existing["planHash"], existing["planHashVersion"] = previous
                    legacy = True
                else:
                    legacy = False
        if not same:
            return _json({"error": "duplicate_mismatch",
                          "message": "chainId %s is already used by a different plan: %s"
                                     % (chain_id, why or "the plans differ"),
                          "detail": why,
                          "planHashVersion": existing.get("planHashVersion") or 1,
                          "legacyHash": legacy,
                          "project": store._chain_name(existing),
                          "segments": existing.get("segments") or 0}, 409)
        # Same chain, possibly a new socket id: the app may have been reinstalled, or its
        # id regenerated for this server. Frames follow the newest request; keeping the
        # old one would send them to a socket nobody is on any more.
        if notify_client and existing.get("notifyClientId") != notify_client:
            previous_client = existing.get("notifyClientId")
            existing["notifyClientId"] = notify_client
            try:
                runner.RUNNER.require(existing)
            except runner.StorageUnavailable:
                # Not on disk means not changed: memory must not claim an id the record
                # would lose on the next restart.
                existing["notifyClientId"] = previous_client
        return _json({"accepted": True, "chainId": chain_id, "duplicate": True,
                      "legacyHash": legacy,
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
            tail = 1 if position > 0 and graph.transition_of(step) == graph.TRANSITION_AUTO else 0
            needs = len(step["references"]) + tail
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
    numbering["auto"] = True
    # `剧集/章节/项目` for a project inside a chapter, one level `项目` for a standalone
    # project or an older phone. Written down on the chain so its folder never changes
    # under it afterwards.
    _place_folder(numbering, project)

    record = store.new_record(
        chain_id, template_id, expected, steps, numbering, policy,
    )
    record["notifyClientId"] = notify_client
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


def _free_name(base: str, taken: set) -> str:
    """`base`, or the first free `base-2`, `base-3`… after it.

    No upper bound: a cap that ran out used to fall back to the bare `base`, which is
    already taken — two chains would share one name and overwrite each other's files.
    `taken` is finite, so this loop always terminates.
    """
    if base not in taken:
        return base
    index = 2
    while True:
        candidate = "%s-%d" % (base, index)
        if candidate not in taken:
            return candidate
        index += 1


def _unique_prefix(raw: str) -> str:
    """The project name, or the first free `name-2`, `name-3`… after it."""
    taken = {store._chain_name(record) for record in runner.RUNNER.ordered()}
    return _free_name(graph.sanitize(raw) or "h3", taken)


def _folder_parts(record: dict) -> list:
    """The folder levels a chain's videos live under, as a list of names.

    A chain from 1.3.16 on records them in `numbering.folder`; an older one has only
    its name and sits directly under output/, which is a single level.
    """
    raw = str((record.get("numbering") or {}).get("folder") or "")
    parts = [piece for piece in raw.split("/") if piece]
    if parts:
        return parts
    name = store._chain_name(record)
    return [name] if name else []


def _place_folder(numbering: dict, project: str) -> None:
    """Writes `numbering["prefix"]` and `numbering["folder"]` for a new chain.

    A project submitted from inside a chapter is filed under
    `output/<series>/<chapter>/<project>/`; a standalone project, or one sent by an
    older phone that names no series, stays one level under output/. Every level is
    deduplicated against its siblings only (`name-2`, `name-3`…), so two same-named
    projects in different chapters never push each other aside. A series or chapter is
    recognised by its id, so renaming one in the phone never moves its folder.
    """
    series_id = str(numbering.get("seriesId") or "").strip()
    series_name = str(numbering.get("series") or "").strip()
    chapter_id = str(numbering.get("chapterId") or "").strip()
    chapter_name = str(numbering.get("chapter") or "").strip()

    rows = []
    for record in runner.RUNNER.ordered():
        number = record.get("numbering") or {}
        rows.append((str(number.get("seriesId") or "").strip(),
                     str(number.get("chapterId") or "").strip(),
                     _folder_parts(record)))

    base = graph.sanitize(project) or "h3"
    if not series_id:
        taken = {parts[0] for _, _, parts in rows if parts}
        name = _free_name(base, taken)
        numbering["prefix"] = name
        numbering["folder"] = name
        return

    same_series = [parts for sid, _, parts in rows if sid == series_id and parts]
    if same_series:
        series_folder = same_series[0][0]
    else:
        taken = {parts[0] for _, _, parts in rows if parts}
        series_folder = _free_name(graph.sanitize(series_name) or "series", taken)
    levels = [series_folder]

    if chapter_id:
        same_chapter = [parts for sid, cid, parts in rows
                        if sid == series_id and cid == chapter_id and len(parts) >= 2]
        if same_chapter:
            chapter_folder = same_chapter[0][1]
        else:
            taken = {parts[1] for _, _, parts in rows
                     if len(parts) >= 2 and parts[0] == series_folder}
            chapter_folder = _free_name(graph.sanitize(chapter_name) or "chapter", taken)
        levels.append(chapter_folder)

    taken = {parts[-1] for _, _, parts in rows if parts and parts[:-1] == levels}
    name = _free_name(base, taken)
    numbering["prefix"] = name
    numbering["folder"] = "/".join(levels + [name])


def _position(chain_id: str) -> int:
    """How many waiting chains are actually ahead of this one in the launch order."""
    ahead = 0
    for record in runner.RUNNER.launch_order():
        if record["chainId"] == chain_id:
            return ahead
        if record["state"] in (store.QUEUED, store.RUNNING) and not record.get("archived"):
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
    body = store.summary(record, with_segments=True)
    # Each row also says what that segment renders with now. A re-run rolls a new seed,
    # and this is the only way the phone can tell such a row from one that was never
    # touched — copied rather than written back, so reading a chain never edits it.
    body["segments"] = [
        dict(seg, seed=runner.effective_seed(record, int(seg.get("index") or 0)))
        for seg in record.get("segs") or []
    ]
    return _json(body)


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
    if str(request.query.get("archived") or "").lower() not in ("all", "only", "1", "true"):
        # Archived chains are kept, not deleted, and are hidden from the ordinary list:
        # a sidebar that mixes them in is a sidebar nobody can read.
        records = [record for record in records if not record.get("archived")]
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
    if action == "priority":
        return await _set_priority(request, chain_id)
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


async def _set_priority(request, chain_id: str):
    body, error = await _body(request)
    if error is not None:
        return error
    value = body.get("priority")
    if not _is_int(value):
        return _bad("bad_priority", "priority must be a whole number from %d to %d"
                    % (scheduler.MIN_PRIORITY, scheduler.MAX_PRIORITY))
    record = runner.RUNNER.get(chain_id)
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    if record["state"] != store.QUEUED:
        # Only a chain that has not started can move. Reordering one that is already
        # generating would promise the phone something the GPU cannot deliver, and a
        # paused chain may be halfway through its segments.
        return _json({"error": "not_queued",
                      "message": "only a chain that has not started can change priority"}, 409)
    try:
        scheduler.set_priority(record, value)
    except ValueError as error:
        return _bad("bad_priority", str(error))
    try:
        runner.RUNNER.require(record)
    except runner.StorageUnavailable as error:
        return _json({"error": "storage_unavailable", "message": str(error)}, 503)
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
        return _json({"error": "delete_failed", "message": outcome.get("message") or reason,
                      # The record survived, but files may already be gone. Saying only
                      # "failed" leaves the caller sure of nothing.
                      "files": outcome.get("files") or [],
                      "skipped": outcome.get("skipped") or []}, 500)
    files = outcome.get("files") or []
    skipped = outcome.get("skipped") or []
    # Two answers in one: the record is gone either way, and each file it named is
    # either gone or still there with a reason. A phone that shows only "deleted" hides
    # the videos a locked file kept on disk.
    return _json({"chainId": chain_id, "removed": True, "files": files, "skipped": skipped,
                  "tailsRemoved": outcome.get("tailsRemoved", 0),
                  "outputsRemoved": len(files), "outputsKept": len(skipped)})


def _index_of(request) -> int:
    try:
        return int(request.match_info.get("index") or 0)
    except ValueError:
        return 0


async def segment_retry(request):
    """Runs one segment again — by itself, or with everything after it.

    `mode` is required once something after the target has finished: re-running the
    tail of a chain is GPU time the user has to agree to, not a side effect of fixing
    one segment.
    """
    off = _off(request)
    if off:
        return off
    chain_id = request.match_info.get("chain_id", "")
    index = _index_of(request)
    if index < 1:
        return _bad("bad_segment", "the segment index must be 1 or more")
    body, error = await _body(request)
    if error is not None:
        return error
    mode = body.get("mode")
    if mode is not None and mode not in runner.RETRY_MODES:
        return _bad("bad_mode", "mode must be one of %s" % ", ".join(runner.RETRY_MODES))
    try:
        outcome = runner.RUNNER.retry_segment(chain_id, index, mode)
    except runner.StorageUnavailable as error:
        return _json({"error": "storage_unavailable", "message": str(error)}, 503)
    if outcome.get("reason") == "unknown_chain":
        return _json({"error": "unknown_chain"}, 404)
    if not outcome.get("ok"):
        return _refused(outcome)
    return _json(outcome["chain"])


async def segment_tail(request):
    """Uses a picture from the input folder as this segment's last frame."""
    off = _off(request)
    if off:
        return off
    body, error = await _body(request)
    if error is not None:
        return error
    image = body.get("image")
    if not isinstance(image, str) or not image.strip():
        return _bad("bad_image", "image must be a file name inside the server's input folder")
    chain_id = request.match_info.get("chain_id", "")
    index = _index_of(request)
    try:
        # The picture is copied and decoded before it is accepted, which is file work.
        # The thread only returns what it found; recording it is done below, on the loop,
        # where the chain can be looked at again before anything is written.
        prepared = await asyncio.to_thread(runner.RUNNER.plan_manual_tail, chain_id, index,
                                           image.strip())
        if not prepared.get("ok"):
            return _refused(prepared)
        outcome = runner.RUNNER.commit_manual_tail(chain_id, index, prepared)
    except runner.StorageUnavailable as error:
        return _json({"error": "storage_unavailable", "message": str(error)}, 503)
    if outcome.get("reason") == "unknown_chain":
        return _json({"error": "unknown_chain"}, 404)
    if not outcome.get("ok"):
        return _refused(outcome)
    return _json(outcome["chain"])


async def segment_tail_reextract(request):
    """Cuts this segment's tail again from its own video, as a new version."""
    off = _off(request)
    if off:
        return off
    chain_id = request.match_info.get("chain_id", "")
    index = _index_of(request)
    planned = runner.RUNNER.reextract_tail(chain_id, index)
    if planned.get("reason") == "unknown_chain":
        return _json({"error": "unknown_chain"}, 404)
    if not planned.get("ok"):
        return _refused(planned)
    result = await asyncio.to_thread(_cut_tail, chain_id, index, planned["source"])
    if not result.get("ok"):
        return _json({"error": result.get("reason") or "frame_error",
                      "message": result.get("message") or "the tail frame could not be cut"}, 409)
    try:
        outcome = runner.RUNNER.commit_reextract(chain_id, index, planned["source"], result,
                                                 planned.get("token"))
    except runner.StorageUnavailable as error:
        return _json({"error": "storage_unavailable", "message": str(error)}, 503)
    if not outcome.get("ok"):
        return _json({"error": outcome.get("reason") or "refused",
                      "message": outcome.get("message") or "the tail was not stored"}, 409)
    return _json(outcome["chain"])


def _cut_tail(chain_id: str, index: int, source: str) -> dict:
    record = runner.RUNNER.get(chain_id)
    seg = runner.RUNNER._segment(record or {}, index) or {}
    try:
        version_id, target = tails.reserve(chain_id, seg, "reextract")
        result = frame.extract_tail(source, target)
    except frame.FrameError as error:
        return {"ok": False, "reason": getattr(error, "code", "frame_error"), "message": str(error)}
    except OSError as error:
        return {"ok": False, "reason": "io_error", "message": str(error)}
    result = dict(result)
    result["ok"] = True
    result["versionId"] = version_id
    return result


async def segment_verify(request):
    """Checks one recorded file really exists and decodes. Never re-renders anything."""
    off = _off(request)
    if off:
        return off
    body, error = await _body(request)
    if error is not None:
        return error
    kind = body.get("kind") or "video"
    if kind not in ("video", "tail"):
        return _bad("bad_kind", "kind must be video or tail")
    chain_id = request.match_info.get("chain_id", "")
    index = _index_of(request)
    planned = runner.RUNNER.plan_verify(chain_id, index, kind)
    if not planned.get("ok"):
        return _refused(planned)
    # Decoding a video to answer "is this readable" takes seconds on a long clip and
    # minutes on a slow disk. Off the loop: every other route, including the phone's
    # two-second poll, is served by the same one. What comes back is a measurement, not
    # a record: storing it happens below, where the chain is looked at again.
    result = await asyncio.to_thread(
        integrity.check, planned.get("path"), "image" if kind == "tail" else "video")
    try:
        outcome = runner.RUNNER.commit_verify(chain_id, index, kind, result)
    except runner.StorageUnavailable as error:
        return _json({"error": "storage_unavailable", "message": str(error)}, 503)
    if outcome.get("reason") == "unknown_chain":
        return _json({"error": "unknown_chain"}, 404)
    if not outcome.get("ok"):
        return _refused(outcome)
    return _json(outcome)


async def chain_archive(request):
    off = _off(request)
    if off:
        return off
    body, error = await _body(request)
    if error is not None:
        return error
    flag = body.get("archived")
    if flag is not None and not isinstance(flag, bool):
        return _bad("bad_archive", "archived must be true or false")
    try:
        outcome = runner.RUNNER.archive(request.match_info.get("chain_id", ""),
                                        True if flag is None else flag)
    except runner.StorageUnavailable as error:
        return _json({"error": "storage_unavailable", "message": str(error)}, 503)
    if outcome.get("reason") == "unknown_chain":
        return _json({"error": "unknown_chain"}, 404)
    if not outcome.get("ok"):
        return _json({"error": "protected",
                      "message": outcome.get("message") or "this chain may not be archived"}, 409)
    return _json(outcome["chain"])


async def history_list(request):
    """History as a query: search, status group, template, archived."""
    off = _off(request)
    if off:
        return off
    try:
        limit = max(1, min(200, int(request.query.get("limit") or 50)))
        offset = max(0, int(request.query.get("offset") or 0))
    except ValueError:
        return _bad("bad_page", "limit and offset must be whole numbers")
    archived = str(request.query.get("archived") or "").lower()
    window = {}
    for name in ("since", "until"):
        raw = request.query.get(name)
        if raw in (None, ""):
            continue
        try:
            value = int(raw)
        except ValueError:
            return _bad("bad_%s" % name, "%s must be a millisecond timestamp" % name)
        if value < 0:
            return _bad("bad_%s" % name, "%s must not be negative" % name)
        window[name] = value
    attention = None
    raw_attention = request.query.get("attention")
    if raw_attention not in (None, ""):
        text = str(raw_attention).strip().lower()
        if text in ("1", "true", "yes", "only"):
            attention = True
        elif text in ("0", "false", "no"):
            attention = False
        else:
            return _bad("bad_attention", "attention must be true or false")
    page, total = history.query(
        runner.RUNNER.ordered(),
        q=request.query.get("q"),
        status=request.query.get("status"),
        template=request.query.get("template"),
        archived=archived if archived in ("all", "only") else "hide",
        since=window.get("since"),
        until=window.get("until"),
        attention=attention,
        limit=limit,
        offset=offset,
    )
    return _json({
        "chains": [store.summary(record) for record in page],
        "total": total,
        "offset": offset,
        "limit": limit,
        "more": offset + len(page) < total,
    })


async def chain_events(request):
    off = _off(request)
    if off:
        return off
    chain_id = request.match_info.get("chain_id", "")
    if not runner.RUNNER.get(chain_id):
        return _json({"error": "unknown_chain"}, 404)
    try:
        limit = max(1, min(1000, int(request.query.get("limit") or 200)))
    except ValueError:
        return _bad("bad_limit", "limit must be a whole number")
    return _json({"chainId": chain_id, "events": runner.RUNNER.events_of(chain_id, limit)})


async def event_stream(request):
    off = _off(request)
    if off:
        return off
    return await stream.handle(request)


async def chain_diagnostics(request):
    """A ZIP with everything needed to explain this chain, with paths taken out."""
    off = _off(request)
    if off:
        return off
    record = runner.RUNNER.get(request.match_info.get("chain_id", ""))
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    include_prompts = str(request.query.get("prompts") or "") in ("1", "true", "yes")
    include_graph = str(request.query.get("graphs") or "") in ("1", "true", "yes")
    try:
        payload = diagnostics.build(record, include_prompts=include_prompts,
                                    include_graph=include_graph)
    except Exception as error:  # noqa: BLE001 - a diagnostic must not 500 silently
        LOGGER.exception("diagnostics failed for %s", record.get("chainId"))
        return _json({"error": "diagnostics_failed", "message": str(error)}, 500)
    return web.Response(body=payload, content_type="application/zip", headers={
        "Content-Disposition": 'attachment; filename="h3relay-%s.zip"' % record.get("chainId"),
    })


async def chain_cleanup(request):
    """Deletes several finished chains at once — and refuses every protected one."""
    off = _off(request)
    if off:
        return off
    body, error = await _body(request)
    if error is not None:
        return error
    ids = body.get("chainIds")
    if not isinstance(ids, list) or not ids or len(ids) > 100:
        return _bad("bad_chain_ids", "chainIds must be a list of 1-100 chain ids")
    outputs = body.get("outputs") is True
    removed, refused, file_results = [], [], {}
    for chain_id in ids:
        if not isinstance(chain_id, str) or not store.valid_id(chain_id):
            refused.append({"chainId": str(chain_id)[:64], "reason": "bad_id"})
            continue
        record = runner.RUNNER.get(chain_id)
        if not record:
            refused.append({"chainId": chain_id, "reason": "unknown_chain"})
            continue
        reason = history.protected(record)
        if reason:
            # The same guard the frontend applies, enforced where it cannot be skipped.
            refused.append({"chainId": chain_id, "reason": "protected", "message": reason})
            continue
        outcome = runner.RUNNER.forget(chain_id, outputs)
        files = outcome.get("files") or []
        skipped = outcome.get("skipped") or []
        if outputs and (files or skipped):
            # Kept out of `removed`, which is a list of ids the frontend already reads.
            # A file that could not be removed has to survive the batch, or a cleanup of
            # twenty chains silently loses the one video a player was holding open.
            file_results[chain_id] = {"files": files, "skipped": skipped}
        if outcome.get("removed"):
            removed.append(chain_id)
        else:
            refused.append({"chainId": chain_id, "reason": outcome.get("reason") or "failed",
                            "files": files, "skipped": skipped})
    return _json({"removed": removed, "refused": refused, "fileResults": file_results})


async def project_export(request):
    off = _off(request)
    if off:
        return off
    body, error = await _body(request)
    if error is not None:
        return error
    chain_id = body.get("chainId")
    record = runner.RUNNER.get(chain_id) if isinstance(chain_id, str) else None
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    payload = projects.export(record, include_graphs=body.get("graphs") is not False)
    return web.Response(body=payload, content_type="application/zip", headers={
        "Content-Disposition": 'attachment; filename="%s.h3project.zip"' % store._chain_name(record),
    })


async def project_import(request):
    """Reads a package and stores it as a draft: nothing runs until the user asks."""
    off = _off(request)
    if off:
        return off
    if request.content_length and request.content_length > projects.MAX_BYTES:
        return _json({"error": "too_large",
                      "message": "the package is larger than %d MB" % (projects.MAX_BYTES // (1024 * 1024))}, 413)
    raw = await request.read()
    if not raw:
        return _bad("empty", "the request body is empty")
    try:
        loaded, issues = projects.load(raw)
    except ValueError as error:
        return _bad("bad_package", str(error))
    draft_id = str(uuid.uuid4())[:12]
    record = projects.as_draft(loaded, "draft-%s" % draft_id)
    try:
        projects.save_draft(record)
    except OSError as error:
        return _json({"error": "store_failed", "message": str(error)}, 500)
    return _json({"draft": True, "chainId": record["chainId"], "segments": record["segments"],
                  "issues": issues, "project": store._chain_name(record)})


async def drafts_list(request):
    off = _off(request)
    if off:
        return off
    drafts = projects.load_drafts()
    return _json({"drafts": [{"chainId": item.get("chainId"),
                              "project": store._chain_name(item),
                              "segments": item.get("segments"),
                              "templateId": item.get("templateId"),
                              "importedFrom": item.get("importedFrom"),
                              "parentChainId": item.get("parentChainId")}
                             for item in drafts]})


async def draft_delete(request):
    off = _off(request)
    if off:
        return off
    draft_id = request.match_info.get("draft_id", "")
    if not store.valid_id(draft_id):
        return _bad("bad_draft_id", "draft id is not usable")
    if not projects.drop_draft(draft_id):
        return _json({"error": "unknown_draft"}, 404)
    return _json({"chainId": draft_id, "removed": True})


async def draft_detail(request):
    """One draft with its plan, so an imported or branched project can be edited."""
    off = _off(request)
    if off:
        return off
    draft = projects.get_draft(request.match_info.get("draft_id", ""))
    if not draft:
        return _json({"error": "unknown_draft"}, 404)
    return _json(store.summary(draft, with_segments=True))


async def draft_update(request):
    """Edits a draft. Only the fields a person is allowed to decide are taken.

    A draft is a project that has not run: its numbering, policy and plan can still be
    changed, but its identity, its state machine and its segment rows belong to the
    plugin. Editing those through this route would produce a record that never went
    through the checks above.
    """
    off = _off(request)
    if off:
        return off
    draft_id = request.match_info.get("draft_id", "")
    draft = projects.get_draft(draft_id)
    if not draft:
        return _json({"error": "unknown_draft"}, 404)
    body, error = await _body(request)
    if error is not None:
        return error
    unknown = sorted(set(body) - set(projects.EDITABLE))
    if unknown:
        return _bad("bad_field", "these fields cannot be edited on a draft: %s"
                    % ", ".join(unknown))
    plan = body.get("plan")
    if plan is not None:
        if not isinstance(plan, list) or not 1 <= len(plan) <= MAX_SEGMENTS:
            return _bad("bad_plan", "plan must be a list of 1 to %d segments" % MAX_SEGMENTS)
        for position, step in enumerate(plan, start=1):
            if not isinstance(step, dict):
                return _bad("bad_plan", "segment %d is not an object" % position)
            prompt = step.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return _bad("bad_plan", "segment %d has no prompt" % position)
            params = step.get("params") or {}
            if not isinstance(params, dict):
                return _bad("bad_plan", "segment %d params is not an object" % position)
            for key in PARAM_RANGES:
                if key in params and params[key] is not None:
                    reason = _checked_number(params[key], key)
                    if reason:
                        return _bad("bad_plan", "segment %d params.%s %s" % (position, key, reason))
            built = step.get("graph")
            if built is not None and not isinstance(built, dict):
                return _bad("bad_plan", "segment %d graph is not an object" % position)
            if built:
                wanted = (params.get("transition") if isinstance(params, dict) else None)
                if wanted is not None and wanted not in graph.TRANSITIONS:
                    return _bad("bad_plan", "segment %d params.transition must be one of %s"
                                % (position, ", ".join(graph.TRANSITIONS)))
                problems = graph.precheck(built, position, step.get("startImage") or None,
                                          graph.transition_of(step))
                if problems:
                    return _bad("graph_broken", "segment %d: %s" % (position, "; ".join(problems)))
            raw_references = step.get("references")
            if raw_references is not None:
                if not isinstance(raw_references, list):
                    return _bad("bad_plan", "segment %d references is not a list" % position)
                for picture in raw_references:
                    if not isinstance(picture, str):
                        return _bad("bad_plan", "segment %d references holds a %s"
                                    % (position, type(picture).__name__))
                    reason = graph.outside_input(picture)
                    if reason:
                        return _bad("reference_missing", "segment %d: %s" % (position, reason))
        draft["plan"] = plan
        draft["segments"] = len(plan)
        draft["segs"] = [{"index": item + 1, "state": "pending"} for item in range(len(plan))]
    numbering = body.get("numbering")
    if numbering is not None:
        if not isinstance(numbering, dict):
            return _bad("bad_numbering", "numbering must be an object")
        prefix = numbering.get("prefix")
        if prefix is not None and not isinstance(prefix, str):
            return _bad("bad_numbering", "numbering.prefix must be a string")
        draft["numbering"] = numbering
    policy = body.get("policy")
    if policy is not None:
        problem = _policy_problem(policy)
        if problem:
            return _bad("bad_policy", problem)
        draft["policy"] = policy
    for key in ("title", "description"):
        if key in body:
            value = body.get(key)
            if value is not None and not isinstance(value, str):
                return _bad("bad_%s" % key, "%s must be a string" % key)
            draft[key] = value
    if "defaults" in body:
        if body["defaults"] is not None and not isinstance(body["defaults"], dict):
            return _bad("bad_defaults", "defaults must be an object")
        draft["defaults"] = body["defaults"] or {}
    if "stitch" in body:
        if body["stitch"] is not None and not isinstance(body["stitch"], dict):
            return _bad("bad_stitch", "stitch must be an object")
        draft["stitch"] = body["stitch"] or {}
    try:
        projects.save_draft(draft)
    except OSError as error:
        return _json({"error": "store_failed", "message": str(error)}, 500)
    return _json(store.summary(draft, with_segments=True))


# Draft ids whose submission is already under way. Every route runs in one loop, so a
# set checked and filled without awaiting is enough; two taps 200 ms apart used to read
# the same draft, build two chains, and leave one of them running with nothing pointing
# at it in the sidebar.
_IN_FLIGHT_DRAFTS = set()


async def draft_submit(request):
    """Turns a draft into a real chain and puts it in the queue.

    Everything the create route checks is checked again here, because a draft may have
    been edited (or imported) since: the same text arriving a second time should not be
    the only thing standing between a broken plan and the GPU.
    """
    off = _off(request)
    if off:
        return off
    draft_id = request.match_info.get("draft_id", "")
    if not draft_id or not projects._safe_name(draft_id):
        return _json({"error": "unknown_draft"}, 404)
    if draft_id in _IN_FLIGHT_DRAFTS:
        return _json({"error": "draft_busy",
                      "message": "this draft is already being submitted"}, 409)
    # Claims before the first await, so the second request sees it.
    _IN_FLIGHT_DRAFTS.add(draft_id)
    try:
        return await _draft_submit(request, draft_id)
    finally:
        _IN_FLIGHT_DRAFTS.discard(draft_id)


async def _draft_submit(request, draft_id: str):
    draft = projects.get_draft(draft_id)
    if not draft:
        return _json({"error": "unknown_draft"}, 404)
    body, error = await _body(request)
    if error is not None:
        return error
    plan = list(draft.get("plan") or [])
    if not plan or len(plan) > MAX_SEGMENTS:
        return _bad("bad_plan", "this draft has no segments to run")
    template_id = str(draft.get("templateId") or "")
    graph_only = all(isinstance(step.get("graph"), dict) and step.get("graph") for step in plan)
    if not graph_only:
        if template_id not in templates.BINDINGS:
            return _json({"error": "template_unknown",
                          "message": "this draft uses a workflow this server does not have: %s"
                                     % (template_id or "(none)")}, 409)
        if not templates.relay_capable(template_id):
            return _json({"error": "template_no_relay",
                          "message": "this workflow cannot run a chain"}, 409)
        problems = templates.check(template_id)
        if problems:
            return _json({"error": "template_broken", "message": "; ".join(problems)}, 409)
    for position, step in enumerate(plan, start=1):
        built = step.get("graph")
        if built:
            problems = graph.precheck(built, position, step.get("startImage") or None,
                                      graph.transition_of(step))
            if problems:
                return _bad("graph_broken", "segment %d: %s" % (position, "; ".join(problems)))
        else:
            for picture in step.get("references") or []:
                reason = graph.outside_input(picture)
                if reason:
                    return _bad("reference_missing", "segment %d: %s" % (position, reason))
        start_image = step.get("startImage")
        if start_image:
            reason = graph.outside_input(start_image)
            if reason:
                return _bad("start_missing", "segment %d: %s" % (position, reason))
    free = config.disk_free_bytes()
    if free >= 0 and free < MIN_FREE_BYTES:
        return _json({"error": "disk_full",
                      "message": "only %.1f GB free on the output drive" % (free / 1024 ** 3)}, 409)

    chain_id = body.get("chainId")
    if chain_id is None:
        chain_id = "chain-%s" % str(uuid.uuid4())[:12]
    if not isinstance(chain_id, str) or not store.valid_id(chain_id):
        return _bad("bad_chain_id", "chainId must be 1-64 characters: letters, digits, _ . -")
    if chain_id.startswith("draft-") or chain_id.startswith("branch-"):
        return _bad("bad_chain_id", "pick a chain id that is not the draft's own")
    if runner.RUNNER.get(chain_id):
        return _json({"error": "duplicate_chain",
                      "message": "chainId %s is already in use" % chain_id}, 409)

    numbering = dict(draft.get("numbering") or {})
    project = str(numbering.get("prefix") or "").strip() or store._chain_name(draft)
    numbering["auto"] = True
    # Same folder rule as a chain submitted straight from the phone.
    _place_folder(numbering, project)
    record = store.new_record(chain_id, template_id, draft.get("templateHash") or "",
                              plan, numbering, dict(draft.get("policy") or {}))
    for key in ("title", "description", "defaults", "stitch", "parentChainId",
                "parentSegmentIndex", "branchStart"):
        if draft.get(key) is not None:
            record[key] = draft[key]
    record["planHash"] = _plan_digest(template_id, str(draft.get("templateHash") or ""),
                                      plan, numbering, record.get("policy") or {})
    record["planHashVersion"] = PLAN_DIGEST_VERSION
    try:
        runner.RUNNER.add(record)
    except Exception as error_text:
        LOGGER.exception("could not store chain %s from draft %s", chain_id, draft_id)
        return _json({"error": "store_failed",
                      "message": "the chain could not be written to disk: %s" % error_text}, 500)
    # Only now is the draft redundant: its content lives in chains/ and is being run.
    try:
        projects.drop_draft(draft_id)
    except OSError:
        pass
    runner.RUNNER.ensure_started()
    return _json({"accepted": True, "chainId": chain_id, "project": numbering["prefix"],
                  "segments": len(plan), "queuePosition": _position(chain_id),
                  "fromDraft": draft_id})


async def project_copy(request):
    """A second project from an existing one, as a draft. Nothing of the first moves."""
    off = _off(request)
    if off:
        return off
    body, error = await _body(request)
    if error is not None:
        return error
    chain_id = body.get("chainId")
    record = runner.RUNNER.get(chain_id) if isinstance(chain_id, str) else None
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    new_id = "copy-%s" % str(uuid.uuid4())[:12]
    clone = projects.copy(record, new_id)
    try:
        projects.save_draft(clone)
    except OSError as error_text:
        return _json({"error": "store_failed", "message": str(error_text)}, 500)
    return _json({"draft": True, "chainId": clone["chainId"], "segments": clone["segments"],
                  "copiedFrom": record.get("chainId"), "project": store._chain_name(clone)})


async def chain_branch(request):
    """Starts a new project from a finished segment's tail."""
    off = _off(request)
    if off:
        return off
    chain_id = request.match_info.get("chain_id", "")
    record = runner.RUNNER.get(chain_id)
    if not record:
        return _json({"error": "unknown_chain"}, 404)
    index = _index_of(request)
    new_id = "branch-%s" % str(uuid.uuid4())[:12]
    try:
        clone = projects.branch(record, index, new_id)
    except ValueError as error:
        return _json({"error": "cannot_branch", "message": str(error)}, 409)
    try:
        projects.save_draft(clone)
    except OSError as error:
        return _json({"error": "store_failed", "message": str(error)}, 500)
    return _json({"draft": True, "chainId": clone["chainId"], "segments": clone["segments"],
                  "parentChainId": chain_id, "parentSegmentIndex": index})


def _refused(outcome: dict):
    reason = outcome.get("reason")
    if reason == "chain_deleted":
        # Gone is gone: the work was prepared against a chain that no longer exists,
        # so there is no version conflict to resolve and nothing to retry against.
        return _json({"error": reason,
                      "message": outcome.get("message") or _REASONS["chain_deleted"]}, 404)
    status = 409 if reason in ("still_running", "protected", "no_video", "archived",
                               "mode_required", "tail_changed") else 400
    payload = {"error": reason or "refused",
               "message": outcome.get("message") or _REASONS.get(reason, "the request was refused")}
    if outcome.get("following"):
        payload["following"] = outcome["following"]
    return _json(payload, status)


_REASONS = {
    "still_running": "this chain is queued or running; stop it first",
    "bad_segment": "that segment number is not part of this chain",
    "no_video": "this segment has no video to cut a tail from",
    "protected": "this chain needs review and cannot be changed in bulk",
    "archived": "this chain is archived; unarchive it before re-running",
    "mode_required": "segments after this one are finished; choose what to re-run",
    "tail_changed": "this segment's tail was changed while the last request was running",
    "chain_deleted": "this chain was deleted while the request was running",
}


async def _body(request):
    """(object, None) or (None, error response). Strict: an object, or nothing.

    The two halves are a pair, not a maybe-object: an empty body is a valid `{}`, so a
    caller cannot tell "no body" from "refused" by looking at the payload alone.
    """
    if not request.can_read_body or not request.content_length:
        return {}, None
    try:
        body = await request.json()
    except Exception:
        return None, _bad("bad_json", "the body is not JSON")
    if body is None:
        return {}, None
    if not isinstance(body, dict):
        return None, _bad("bad_body", "the body must be a JSON object")
    return body, None


def register_routes() -> None:
    global REGISTERED
    if REGISTERED:
        return
    from server import PromptServer  # type: ignore

    routes = PromptServer.instance.routes
    routes.get("/h3relay/info")(info)
    routes.get("/h3relay/health")(health)
    routes.get("/h3relay/system")(system)
    routes.get("/h3relay/chains")(chain_list)
    routes.get("/h3relay/history")(history_list)
    routes.post("/h3relay/chains/cleanup")(chain_cleanup)
    routes.post("/h3relay/chain")(create_chain)
    routes.get("/h3relay/events")(event_stream)
    routes.post("/h3relay/project/export")(project_export)
    routes.post("/h3relay/project/import")(project_import)
    routes.get("/h3relay/drafts")(drafts_list)
    routes.get("/h3relay/drafts/{draft_id}")(draft_detail)
    routes.patch("/h3relay/drafts/{draft_id}")(draft_update)
    routes.post("/h3relay/drafts/{draft_id}/submit")(draft_submit)
    routes.delete("/h3relay/drafts/{draft_id}")(draft_delete)
    routes.post("/h3relay/project/copy")(project_copy)
    # Registered before the `{action}` catch-all: aiohttp matches in order, and a chain
    # id named "events" or "segments" would otherwise be swallowed by it.
    routes.get("/h3relay/chain/{chain_id}")(chain_status)
    routes.delete("/h3relay/chain/{chain_id}")(chain_delete)
    routes.get("/h3relay/chain/{chain_id}/results")(chain_results)
    routes.get("/h3relay/chain/{chain_id}/events")(chain_events)
    routes.get("/h3relay/chain/{chain_id}/diagnostics")(chain_diagnostics)
    routes.post("/h3relay/chain/{chain_id}/claimed")(chain_claimed)
    routes.post("/h3relay/chain/{chain_id}/archive")(chain_archive)
    routes.post("/h3relay/chain/{chain_id}/segment/{index}/retry")(segment_retry)
    routes.post("/h3relay/chain/{chain_id}/segment/{index}/tail")(segment_tail)
    routes.post("/h3relay/chain/{chain_id}/segment/{index}/tail/reextract")(segment_tail_reextract)
    routes.post("/h3relay/chain/{chain_id}/segment/{index}/verify")(segment_verify)
    routes.post("/h3relay/chain/{chain_id}/branch/{index}")(chain_branch)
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

