"""Offline checks for the plugin — no ComfyUI process, no GPU, no files written.

Run from anywhere:  python tools/selfcheck.py
It proves four things per template: every mapped cell exists, the values land in
those cells, the tail frame takes the right socket on the second segment, and no
unused reference socket survives to send a template's sample picture along.
"""

import asyncio
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
PKG = os.path.join(PLUGIN, "h3relay")
sys.path.insert(0, PLUGIN)

_spec = importlib.util.spec_from_file_location(
    "h3relay", os.path.join(PKG, "__init__.py"), submodule_search_locations=[PKG]
)
_module = importlib.util.module_from_spec(_spec)
sys.modules["h3relay"] = _module
_spec.loader.exec_module(_module)

from h3relay import graph, store, templates  # noqa: E402

PARAMS = {"width": 1008, "height": 608, "seconds": 5, "steps": 8, "fps": 24}
PROMPT = "a test prompt"
FAILURES: list[str] = []


def expect(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)


def cell(doc: dict, path) -> object:
    node = doc.get(path[0]) or {}
    return (node.get("inputs") or {}).get(path[1])


def check_template(template_id: str) -> None:
    binding = templates.BINDINGS[template_id]
    problems = templates.check(template_id)
    expect(not problems, "%s: %s" % (template_id, "; ".join(problems)))
    if problems:
        return

    print("  %-26s digest %s  family %s" % (template_id, templates.digest(template_id), binding["family"]))

    refs = ["ref-a.png", "ref-b.png"] if binding["family"] == "refs" else None

    first = graph.build(template_id, PROMPT, PARAMS, 12345, "h3_seq_01", "start.png", refs or [], 1)
    expect(cell(first, binding["prompt"]) == PROMPT, "%s: prompt not written" % template_id)
    expect(cell(first, binding["seed"]) == 12345, "%s: seed not written" % template_id)
    expect(cell(first, binding["prefix"]) == "h3_seq_01", "%s: prefix not written" % template_id)
    expect(cell(first, binding["duration"]) == 5.0, "%s: seconds not written" % template_id)
    expect(cell(first, binding["steps"]) == 8, "%s: steps not written" % template_id)
    core = first[binding["core"]]["inputs"]
    expect(core.get("width") == 1008 and core.get("height") == 608,
           "%s: exact size did not reach the core" % template_id)

    # A chain carries words and pictures, never a recording. A leftover audio socket
    # points at a `{{audio}}` placeholder, which the server rejects — and then the
    # video node is skipped and the segment ends with no video at all.
    expect(not [key for key in core if key.startswith("ref_audios.")],
           "%s: reference audio sockets survived into the graph" % template_id)
    expect("{{" not in json.dumps(first, ensure_ascii=False),
           "%s: an unfilled placeholder survived into the graph" % template_id)
    expect(not [node for node in first.values()
                if node.get("class_type") in ("VHS_LoadAudioUpload",)],
           "%s: an audio loader survived into the graph" % template_id)

    if binding["family"] in ("frames", "guide"):
        loader = templates.entry_loader(binding, first)
        expect(bool(loader), "%s: no start loader" % template_id)
        if loader:
            expect(first[loader]["inputs"]["image"] == "start.png",
                   "%s: start image not attached" % template_id)
    else:
        live = [key for key in core if key.startswith("ref_images.ref_image_")]
        expect(len(live) == len(refs), "%s: %d reference sockets left, expected %d"
               % (template_id, len(live), len(refs)))

    second = graph.build(template_id, PROMPT, PARAMS, 12346, "h3_seq_02", "tail.png", refs or [], 2)
    if binding["family"] in ("frames", "guide"):
        loader = templates.entry_loader(binding, second)
        expect(bool(loader) and second[loader]["inputs"]["image"] == "tail.png",
               "%s: tail did not replace the start image" % template_id)
    else:
        core2 = second[binding["core"]]["inputs"]
        live = sorted(key for key in core2 if key.startswith("ref_images.ref_image_"))
        expect(len(live) == len(refs) + 1,
               "%s: tail was not appended as a reference" % template_id)
        images = []
        for key in live:
            link = core2[key]
            images.append(second[str(link[0])]["inputs"]["image"])
        expect(images[-1] == "tail.png", "%s: the appended reference is not the tail" % template_id)
        expect(images[:len(refs)] == refs, "%s: user references lost their order" % template_id)


def check_numbering() -> None:
    expect(graph.segment_prefix({"auto": True, "prefix": "h3_seq"}, 1) == "h3_seq_01", "numbering 1")
    expect(graph.segment_prefix({"auto": True, "prefix": "h3_seq"}, 12) == "h3_seq_12", "numbering 12")
    expect(graph.segment_prefix({"auto": False, "prefix": "run7"}, 3) == "run7", "numbering off")
    expect(graph.segment_prefix({"auto": True}, 2) == "h3_seq_02", "numbering default base")
    expect(graph.segment_prefix({"auto": True, "prefix": "a/b c"}, 1) == "a_b_c_01", "numbering sanitized")
    # One folder per project: the folder rides along with the prefix, and only a saver
    # that turns it into a directory gets it.
    expect(graph.project_folder({"prefix": "pp", "folder": "pp"}) == "pp", "project folder")
    expect(graph.project_folder({"prefix": "pp"}) == "", "flat chain before 1.3.16")
    expect(graph.project_folder({"prefix": "pp", "folder": "剧/章/pp"}) == "剧/章/pp",
           "nested project folder (1.3.17)")
    expect(graph.project_folder({"folder": "a/b/c/d"}) == "a/b/c", "folder depth capped at three")
    expect(graph.placed_prefix("pp_01", "pp", {"class_type": "VHS_VideoCombine"}) == "pp/pp_01",
           "folder for a saver that makes one")
    expect(graph.placed_prefix("pp_01", "pp", {"class_type": "SaveVideo"}) == "pp/pp_01",
           "folder for the core saver")
    expect(graph.placed_prefix("pp_01", "pp", {"class_type": "SaveVideoH264"}) == "pp_01",
           "no folder for an unknown saver")
    expect(graph.placed_prefix("pp_01", "", {"class_type": "VHS_VideoCombine"}) == "pp_01",
           "flat when there is no folder")


def function_body(text: str, name: str) -> str:
    """The source of one function, from its `def` to the next top-level `def`."""
    start = text.find("def %s(" % name)
    if start < 0:
        return ""
    end = text.find("\ndef ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def check_no_deletion() -> None:
    """Nothing removes a file except the doors this plugin owns.

    A chain's record and its videos are the only copy of what happened; the plugin may
    not clear either on its own. `store.delete` is the record door, `Runner.forget` the
    single place a video can go, and both only run from a `DELETE` the user asked for.

    Two more are allowed and both are narrower than that:
      - `store.save` unlinks the temporary file it has just written, when the write
        failed — a file this process created a line earlier and never published.
      - `frame._drop` unlinks the probe picture one extraction wrote, and it refuses
        any path outside the plugin's own `.probe` folder. Every extraction used to
        share one probe name, so a manual re-extract of one chain could decide where
        to cut from another chain's video.

    `Runner.forget` also removes the chain's own tail folder (`input/h3_tails/<id>/`)
    when the caller asked for the outputs to go; it is reached only through
    `_tail_folder`, which pins the path to that one folder under the input directory.
    The project's own output folder is removed the same way, with `os.rmdir` only, so it
    and its empty parents can go only once they are already empty; `_project_folder`
    pins the path inside output/, at most three levels deep (series/chapter/project).
    """
    banned = re.compile(r"\bos\.remove\b|\bos\.unlink\b|\bshutil\.rmtree\b|\bos\.rmdir\b")
    allowed = {
        "store.py": ("def delete(", 2, None),
        "runner.py": ("def forget(", 3, None),
        "frame.py": ("def _drop(", 2, "def _drop("),
    }
    for root, _dirs, files in os.walk(PLUGIN):
        if "tools" in root or "tests" in root:
            continue
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
            matches = banned.findall(text)
            if not matches:
                continue
            if name not in allowed:
                expect(False, "deletion call in %s: %s" % (name, matches[0]))
                continue
            door, count, guarded = allowed[name]
            expect(len(matches) == count and door in text,
                   "%s has %d deletion calls but no single %r door" % (name, len(matches), door))
            if guarded == "def _drop(":
                # The guard has to be inside the function that deletes, not merely
                # somewhere in the file: that is what keeps a video path out of reach.
                expect("_probe_dir()" in function_body(text, "_drop"),
                       "frame._drop removes a file without checking it is a probe")
            if name == "runner.py":
                forget = function_body(text, "forget")
                expect("shutil.rmtree(" in forget and "_tail_folder(" in forget,
                       "runner.py deletes something other than its videos and own tail folder")
                expect("os.rmdir(" in forget and "_project_folder(" in forget,
                       "runner.py removes an output folder without pinning it to the chain's own")


def check_panel() -> None:
    """The sidebar panel is optional to ComfyUI, so its absence must be caught here."""
    init_path = os.path.join(PLUGIN, "__init__.py")
    with open(init_path, "r", encoding="utf-8") as handle:
        init_text = handle.read()
    expect('WEB_DIRECTORY = "./web"' in init_text, "__init__.py does not export the web folder")

    panel_path = os.path.join(PLUGIN, "web", "h3relay_panel.js")
    icon_path = os.path.join(PLUGIN, "web", "icons", "relay.svg")
    expect(os.path.isfile(panel_path), "web/h3relay_panel.js is missing")
    expect(os.path.isfile(os.path.join(PLUGIN, "tests", "test_h3relay.py")),
           "tests/test_h3relay.py is missing")
    expect(os.path.isfile(icon_path), "web/icons/relay.svg is missing")
    if not os.path.isfile(panel_path):
        return
    with open(panel_path, "r", encoding="utf-8") as handle:
        panel = handle.read()
    expect("registerSidebarTab" in panel, "the panel never registers a sidebar tab")
    expect("/h3relay/chains" in panel, "the panel does not read the chain list")
    expect("/h3relay/info" in panel, "the panel does not read the plugin info")
    # Everything the panel shows comes from the chain records, so it must be written
    # as text. innerHTML anywhere would make a prompt or a filename able to inject.
    expect("innerHTML" not in panel, "the panel uses innerHTML")
    # The token is gone everywhere; a leftover field or header would mean half a change.
    expect("X-H3Relay-Token" not in panel, "the panel still sends a token")
    expect("h3relay.token" not in panel, "the panel still stores a token")
    expect("h3r-token" not in panel, "the panel still has a token box")
    # A queued chain has not started; a ticking clock would read as work in progress.
    clock_at = panel.find("已用")
    guard = panel[panel.rfind("if (", 0, clock_at):clock_at]
    expect(clock_at > 0 and "queued" not in guard,
           "queued chains still show an elapsed clock")
    total_at = panel.find("`共 ")
    total_guard = panel[panel.rfind("if (", 0, total_at):total_at]
    expect(total_at > 0 and "queued" in total_guard,
           "queued chains still show a total duration")
    # A read that has never landed must not leave an empty box: under a red line that
    # reads as a lost history. The panel says the list has not arrived, and retries at
    # the busy cadence instead of waiting fifteen seconds.
    expect("还没读到任务列表" in panel, "a first read that misses still paints an empty panel")
    # One ceiling for a busy server and a dead one alike made a working server look broken.
    expect("TIMEOUT_BUSY_MS" in panel and "TIMEOUT_IDLE_MS" in panel,
           "the panel reads with a single timeout whatever the server is doing")
    # A slow /info must not discard a list that already arrived: that looked like a delete.
    expect("Promise.allSettled" in panel and "Promise.all(" not in panel,
           "the panel still throws one answer away when the other misses")
    # Clearing wipes every record on the server, and it used to happen on one click: a slip
    # of the finger left twenty finished chains gone with nothing to undo. The button must
    # ask first, say how many go, and say what is kept.
    expect("askClean" in panel and "h3r-ask" in panel,
           "clearing still runs on a single click with no confirmation")
    expect("取消" in panel and "清理 " in panel,
           "the clear confirmation does not name the count and offer a way out")
    expect("视频" in panel and "保留" in panel,
           "the clear confirmation does not say what stays behind")


def check_no_token() -> None:
    """The plugin must answer without any credential: there is no token any more."""
    for name in ("api.py", "config.py"):
        with open(os.path.join(PKG, name), "r", encoding="utf-8") as handle:
            text = handle.read()
        expect("TOKEN_HEADER" not in text, "%s still declares a token header" % name)
        expect("accepts(" not in text, "%s still checks a token" % name)

    try:
        from h3relay import api, config
    except ImportError:
        print("  skipped: run this with ComfyUI's own python to exercise the routes")
        return

    expect("token" not in config.load(), "the config still carries a token")
    expect("panelOpen" not in config.load(), "the config still carries the old sidebar switch")

    class Bare:
        headers = {}
        match_info = {}
        # A page-less call: the list route reads its paging off the query string, so the
        # stand-in has to answer for it the way aiohttp's MultiDict does.
        query = {}

        async def json(self):
            return {}

    listed = asyncio.run(api.chain_list(Bare()))
    expect(listed.status == 200, "the chain list needs a credential (%s)" % listed.status)

    # A request with no header must reach the template gate, not a credential gate.
    class Submitter:
        headers = {}

        async def json(self):
            return {"chainId": "selfcheck-open", "templateId": "ttv_h3_mobile_frames",
                    "segments": 1, "plan": [{"prompt": "a"}], "numbering": {}, "policy": {}}

    gate = asyncio.run(api.create_chain(Submitter()))
    expect(gate.status == 409, "a headerless submission did not reach the template gate (%s)" % gate.status)


def check_relay_gate() -> None:
    """Only the reference-to-video templates may carry a chain."""
    relay = set(templates.relay_supported())
    expect(relay == {"itv_h3_mobile_r2v", "itv_h3_mobile_r2v_turbo"},
           "relay templates drifted: %s" % sorted(relay))
    expect(not templates.relay_capable("ttv_h3_mobile_frames"), "frames template accepts a chain")
    expect(not templates.relay_capable("itv_h3_mobile_guide_turbo"), "guide template accepts a chain")
    expect(not templates.relay_capable("no_such_template"), "unknown template reported as chainable")

    try:
        from h3relay import api
    except ImportError:
        print("  skipped: run this with ComfyUI's own python to exercise the submission gate")
        return

    class FakeRequest:
        headers = {}

        def __init__(self, body):
            self._body = body

        async def json(self):
            return self._body

    body = {
        "chainId": "selfcheck-gate",
        "templateId": "ttv_h3_mobile_frames",
        "segments": 2,
        "plan": [{"prompt": "a"}, {"prompt": "b"}],
        "numbering": {},
        "policy": {},
    }
    response = asyncio.run(api.create_chain(FakeRequest(body)))
    expect(response.status == 409, "a chain on a non-relay template was accepted (%s)" % response.status)
    payload = json.loads(response.text)
    expect(payload.get("error") == "template_no_relay",
           "wrong error for a non-relay template: %s" % payload.get("error"))
    expect(set(payload.get("relayTemplates") or []) == relay,
           "the refusal does not list the templates that can relay")


def check_routes() -> None:
    """Register the routes against a stand-in server and inspect what was mounted."""
    try:
        import aiohttp  # noqa: F401
    except ImportError:
        print("  skipped: run this with ComfyUI's own python to check the routes")
        return

    import types

    class FakeRoutes:
        def __init__(self) -> None:
            self.paths: list[tuple[str, str]] = []

        def get(self, path):
            def decorate(handler):
                self.paths.append(("GET", path))
                return handler

            return decorate

        def post(self, path):
            def decorate(handler):
                self.paths.append(("POST", path))
                return handler

            return decorate

        def delete(self, path):
            def decorate(handler):
                self.paths.append(("DELETE", path))
                return handler

            return decorate

        def patch(self, path):
            def decorate(handler):
                self.paths.append(("PATCH", path))
                return handler

            return decorate

    instance = type("Instance", (), {"routes": FakeRoutes()})()
    server = types.ModuleType("server")
    server.PromptServer = type("PromptServer", (), {"instance": instance})
    sys.modules["server"] = server

    from h3relay import api

    api.register_routes()
    mounted = instance.routes.paths
    for method, path in mounted:
        print("  %-4s %s" % (method, path))
    expect(len(mounted) >= 20, "expected at least 20 routes, got %d" % len(mounted))
    expect(("DELETE", "/h3relay/chain/{chain_id}") in mounted, "no route deletes a chain")
    expect(("GET", "/h3relay/health") in mounted, "no health route")
    expect(not any("panel" in path for _method, path in mounted),
           "a sidebar-only route survived; there is one surface now")
    for path in ("/h3relay/history", "/h3relay/chains/cleanup", "/h3relay/events",
                 "/h3relay/project/export", "/h3relay/project/import",
                 "/h3relay/chain/{chain_id}/events",
                 "/h3relay/chain/{chain_id}/diagnostics",
                 "/h3relay/chain/{chain_id}/archive",
                 "/h3relay/chain/{chain_id}/segment/{index}/retry",
                 "/h3relay/chain/{chain_id}/segment/{index}/tail",
                 "/h3relay/chain/{chain_id}/segment/{index}/tail/reextract",
                 "/h3relay/chain/{chain_id}/segment/{index}/verify",
                 "/h3relay/chain/{chain_id}/branch/{index}"):
        expect(any(item == path for _method, item in mounted), "route %s is missing" % path)
    # The per-segment and per-chain tools are registered before the `{action}` catch-all,
    # or a chain named "events" would be answered by the wrong handler.
    order = [path for _method, path in mounted]
    catch_all = order.index("/h3relay/chain/{chain_id}/{action}")
    for path in order:
        if path.startswith("/h3relay/chain/{chain_id}/") and path != "/h3relay/chain/{chain_id}/{action}":
            expect(order.index(path) < catch_all,
                   "%s is registered after the {action} catch-all" % path)
    payload = api._info()
    expect(payload["plugin"] == "h3-relay", "info payload is wrong")
    expect(len(payload["templates"]) == 4, "info reports %d templates" % len(payload["templates"]))
    expect(tuple(payload["tailBackoffMs"]) == (150, 250, 450, 700), "tail backoff drifted from 150/250/450/700")
    expect(payload["maxEdge"] == 1280, "max edge drifted from 1280")
    expect(payload["refSlots"] == {"itv_h3_mobile_r2v": 9, "itv_h3_mobile_r2v_turbo": 9},
           "info reports reference slots of %s" % (payload["refSlots"],))
    expect(api._off(type("R", (), {"headers": {}})()) is None,
           "a request was refused while the plugin is enabled")


def check_per_segment_plan() -> None:
    """Each segment must run on its own wording, size, steps, seed and pictures.

    The phone queues a segment with the settings it was added at, and later segments
    may add a picture; flattening the chain onto one set would silently change what
    the user asked for.
    """
    from h3relay import runner, store

    plan = [
        {"prompt": "first", "params": {"width": 640, "height": 384, "seconds": 4, "steps": 6},
         "references": ["a.png"], "seed": 11},
        {"prompt": "second", "params": {"width": 704, "height": 480, "seconds": 6, "steps": 9},
         "references": ["a.png", "b.png"], "seed": 22},
    ]
    record = store.new_record("check-2", "itv_h3_mobile_r2v", "x", plan,
                              {"auto": True, "prefix": "pp"}, {})
    record["tail"] = "tail.png"
    case = runner.Runner()

    first = case._graph_for(record, 1)
    second = case._graph_for(record, 2)

    for graph_doc, prompt, size, steps, seed, prefix in (
        (first, "first", (640, 384), 6, 11, "pp_01"),
        (second, "second", (704, 480), 9, 22, "pp_02"),
    ):
        expect(cell(graph_doc, ("886", "text")) == prompt, "the segment's own prompt was not used")
        core = (graph_doc.get("136") or {}).get("inputs") or {}
        expect((core.get("width"), core.get("height")) == size,
               "segment size %s did not reach the core" % (size,))
        expect(cell(graph_doc, ("124", "steps")) == steps, "segment steps did not reach the sampler")
        expect(cell(graph_doc, ("910", "seed")) == seed, "segment seed did not reach the core")
        expect(cell(graph_doc, ("908", "filename_prefix")) == prefix, "segment numbering is wrong")

    pictures = [name for _slot, name in sorted(
        (slot, (first.get(node) or {}).get("inputs", {}).get("image"))
        for slot, node in _ref_slots(first).items())]
    expect(pictures == ["a.png"], "segment 1 carried %s" % (pictures,))

    pictures = [name for _slot, name in sorted(
        (slot, (second.get(node) or {}).get("inputs", {}).get("image"))
        for slot, node in _ref_slots(second).items())]
    # The rule the whole chain rests on: the tail is the last picture, never in between.
    expect(pictures == ["a.png", "b.png", "tail.png"],
           "segment 2 carried %s instead of its own pictures with the tail last" % (pictures,))

    from h3relay import templates

    # The node declares max 9 for both; the Turbo template wires only six of them and
    # must still be able to take nine pictures.
    expect(templates.ref_slot_count("itv_h3_mobile_r2v") == 9, "the reference slot count is wrong")
    expect(templates.ref_slot_count("itv_h3_mobile_r2v_turbo") == 9,
           "the turbo template was counted by its wires instead of the node's own limit")

    turbo = graph.build("itv_h3_mobile_r2v_turbo", "p", {}, 1, "pp_02", "tail.png",
                        ["p%d.png" % index for index in range(1, 9)], 2)
    filled = [name for _slot, name in sorted(
        (slot, (turbo.get(node) or {}).get("inputs", {}).get("image"))
        for slot, node in templates.ref_loaders(turbo, "151:11").items())]
    expect(filled == ["p%d.png" % index for index in range(1, 9)] + ["tail.png"],
           "the turbo template did not take eight pictures plus the tail: %s" % (sorted(filled),))
    extra = [node_id for node_id in turbo if node_id.startswith("h3relay_ref_")]
    expect(len(extra) == 3, "the turbo template gained %d extra loaders instead of 3" % len(extra))
    full = store.new_record(
        "check-3", "itv_h3_mobile_r2v", "x",
        [{"prompt": "a", "references": ["a.png"]}] +
        [{"prompt": "b", "references": ["p%d.png" % index for index in range(9)]}],
        {}, {})
    full["tail"] = "tail.png"
    try:
        case._graph_for(full, 2)
        FAILURES.append("a segment with every slot filled still took the tail")
    except graph.PlanError:
        pass


def _ref_slots(graph_doc: dict) -> dict:
    """The reference sockets this built graph still carries, in slot order."""
    from h3relay import templates

    return templates.ref_loaders(graph_doc, "136")


def check_project_name() -> None:
    """The project name is the chain's identity, and a reused one gets a suffix."""
    from h3relay import api, runner

    keep = runner.RUNNER.records
    was_loaded = runner.RUNNER._loaded
    try:
        runner.RUNNER._loaded = True
        runner.RUNNER.records = {
            "a": {"chainId": "a", "numbering": {"prefix": "proj"}, "createdAt": 1},
            "b": {"chainId": "b", "numbering": {"prefix": "proj-2"}, "createdAt": 2},
        }
        expect(api._unique_prefix("proj") == "proj-3",
               "a reused project name did not get a free suffix")
        expect(api._unique_prefix("fresh") == "fresh", "a free project name was changed")
        expect(api._unique_prefix("a/b c") == "a_b_c", "a project name was not made filename safe")
    finally:
        runner.RUNNER.records = keep
        runner.RUNNER._loaded = was_loaded


def check_chain_control() -> None:
    """What pause and stop are allowed to do, exercised on a throwaway runner.

    Both rules exist to protect information the user cannot get back: the reason a
    chain failed, and an honest answer about whether the card is still working.
    """
    from h3relay import config, runner, store

    original = config.CHAINS_PATH
    scratch = tempfile.mkdtemp(prefix="h3r-check-")
    config.CHAINS_PATH = scratch
    try:
        case = runner.Runner()
        case.add(store.new_record("check-1", "itv_h3_mobile_r2v", "x",
                                  [{"prompt": "a", "references": ["ref.png"]},
                                   {"prompt": "b", "references": ["ref.png"]}],
                                  {}, {}))
        record = case.get("check-1")
        record["state"] = store.RUNNING
        record["segs"][0]["state"] = "running"

        asked = case.pause("check-1")
        expect(asked["state"] == store.RUNNING, "pause mid-segment reported the card as idle")
        expect(asked["pauseRequested"] is True, "pause mid-segment left no request behind")
        expect(store.summary(asked)["pauseRequested"] is True, "the summary drops the pause request")
        back = case.resume("check-1")
        expect(back["pauseRequested"] is False and back["state"] == store.RUNNING,
               "resume did not withdraw the pause request")

        record["segs"][0]["state"] = "done"
        record["segs"][1]["state"] = "running"
        expect(case.pause("check-1")["state"] == store.RUNNING, "a fresh segment was paused mid-flight")

        record["state"] = store.FAILED
        record["error"] = "segment 1: out of memory"
        kept = case.stop("check-1", True)
        expect(kept["state"] == store.FAILED and kept["error"] == "segment 1: out of memory",
               "stop overwrote a failed chain's reason")

        record["state"] = store.DONE
        record["error"] = None
        expect(case.stop("check-1")["state"] == store.DONE, "stop turned a finished chain into stopped")

        record["state"] = store.RUNNING
        record["segs"][1]["state"] = "running"
        halted = case.stop("check-1")
        expect(halted["state"] == store.STOPPED, "stop left a running chain alive")
        expect(all(seg["state"] != "running" for seg in halted["segs"]), "stop left a segment marked running")

        expect(runner._timeout_seconds({"policy": {"segmentTimeoutSec": 90}}) == 90.0,
               "the segment timeout is not read from the chain's own policy")
        expect(runner._timeout_seconds({}) == runner.DEFAULT_SEGMENT_TIMEOUT, "the timeout default moved")
    finally:
        config.CHAINS_PATH = original
        shutil.rmtree(scratch, ignore_errors=True)


def check_retry_seed() -> None:
    """A re-run has to render a different clip, or it is GPU time for nothing.

    Every segment of a chain is painted from the project's one seed, so a retry that
    left the plan alone handed back the same video. Checked here because it is a
    property of the record after the call, not of any one route.
    """
    from unittest import mock

    from h3relay import config, runner, store

    original = config.CHAINS_PATH
    scratch = tempfile.mkdtemp(prefix="h3r-seed-")
    config.CHAINS_PATH = scratch
    try:
        case = runner.Runner()
        plan = [{"prompt": "p%d" % index, "params": {}, "references": [],
                 "graph": {"9": {"inputs": {"seed": index * 100}}}} for index in (1, 2)]
        case.add(store.new_record("seed-1", "itv_h3_mobile_r2v", "x", plan, {}, {}))
        record = case.get("seed-1")
        record["state"] = store.DONE
        for seg in record["segs"]:
            seg["state"] = "done"

        before = record["plan"][1]["graph"]["9"]["inputs"]["seed"]
        with mock.patch.object(case, "ensure_started", lambda: None):
            outcome = case.retry_segment("seed-1", 2, "target_only")
        expect(outcome.get("ok") is True, "a re-run of a finished segment was refused")
        after = record["plan"][1]["graph"]["9"]["inputs"]["seed"]
        expect(after != before, "the re-run kept the segment's own seed")
        expect(after != record["plan"][0]["graph"]["9"]["inputs"]["seed"],
               "the re-run re-used the seed of the segment before it")
        expect(record["segs"][1].get("seed") == after, "the row does not say what it renders with")
        expect(runner.effective_seed(record, 2) == after, "the reported seed is not the rolled one")
        attempt = record["segs"][1]["attempts"][-1]
        expect(attempt.get("seedFrom") == before and attempt.get("seedTo") == after,
               "the attempt log does not record the seed change")

        # A seed wired from another node belongs to that node: rewriting it would break
        # the graph the user painted, so nothing is rolled and nothing is claimed.
        record["plan"][0] = {"prompt": "p1", "params": {}, "references": [],
                             "graph": {"9": {"inputs": {"seed": ["7", 0]}}}}
        record["segs"][0]["state"] = "done"
        # The first re-run put the chain back in the queue; this check is about a seed,
        # not about being idle.
        record["state"] = store.DONE
        with mock.patch.object(case, "ensure_started", lambda: None):
            wired = case.retry_segment("seed-1", 1, "target_only")
        expect(wired.get("ok") is True, "a graph with a wired seed could not be re-run")
        expect(record["plan"][0]["graph"]["9"]["inputs"]["seed"] == ["7", 0],
               "a wired seed was rewritten")
        expect(record["segs"][0]["attempts"][-1].get("seedTo") is None,
               "a wired seed was reported as rolled")
    finally:
        config.CHAINS_PATH = original
        shutil.rmtree(scratch, ignore_errors=True)


def check_13_features() -> None:
    """The pieces 1.3.0 adds, checked without a server, a queue or a GPU."""
    import io
    import zipfile

    from h3relay import (events, history, integrity, projects, scheduler, stream,
                         tail as tails)

    expect(store.SCHEMA_VERSION == 3, "schema version is %s, expected 3" % store.SCHEMA_VERSION)
    caps = set(api_capabilities())
    for name in ("segmentRetry", "tailReextract", "manualTail", "integrityCheck",
                 "projectImportExport", "queuePriority", "eventStream"):
        expect(name in caps, "capability %s is missing from /h3relay/info" % name)

    # A tail is a version, never a rewrite. The naming half needs no input folder, so it
    # is checked here; writing one needs a real ComfyUI and is left to the unit tests.
    seg = {"index": 1, "tailVersions": []}
    expect(tails.next_id("selfcheck", seg) == "v001",
           "the first tail version is %s" % tails.next_id("selfcheck", seg))
    seg["tailVersions"].append({"id": "v001", "file": tails.relative("selfcheck", seg, "v001")})
    expect(tails.next_id("selfcheck", seg) == "v002", "a used version id was handed out again")
    expect(tails.relative("selfcheck", seg, "v002") == "h3_tails/selfcheck/segment_001/v002.png",
           "tail files are not kept per chain, per segment and per version")
    # Two segments of one chain must never share a tail file — that collision is what
    # made segment 2's first cut overwrite segment 1's.
    other = {"index": 2, "tailVersions": []}
    expect(tails.relative("selfcheck", other, "v001") != tails.relative("selfcheck", seg, "v001"),
           "two segments of one chain still write the same tail file")

    # Integrity is three-valued, and only a measured file may be called valid.
    result = integrity.check(None, "video")
    expect(result["status"] == "invalid", "an unrecorded file was called %s" % result["status"])
    expect(len(integrity.brief(result)) > 0, "no one-line description for a check result")
    result = integrity.check(os.path.join(tempfile.gettempdir(), "h3r-not-here.mp4"), "video")
    expect(result["status"] == "invalid", "a missing file was called %s" % result["status"])
    expect(integrity.check(None, "video")["status"] != "valid",
           "a file that does not exist was reported as valid")

    # Protected records cannot be swept away by bulk actions.
    expect(history.protected({"needsReview": True}) is not None,
           "a record awaiting review was not protected")
    expect(history.protected({"state": "running"}) is not None,
           "a running record was not protected")
    expect(history.protected({"state": "done"}) is None, "a finished record was protected")

    # Priority is bounded and never preempts.
    record = {"state": "queued", "priority": 0, "createdAt": 1}
    scheduler.set_priority(record, scheduler.MAX_PRIORITY)
    expect(record["priority"] == scheduler.MAX_PRIORITY, "priority was not applied")
    try:
        scheduler.set_priority(record, scheduler.MAX_PRIORITY + 1)
        expect(False, "an out-of-range priority was accepted")
    except ValueError:
        pass

    # A project package is a ZIP with the plan inside, and nothing else.
    package = store.new_record("selfcheck", "itv_h3_mobile_r2v", "x",
                               [{"prompt": "p", "params": {}, "references": [],
                                 "seed": 1, "startImage": None, "graph": None}],
                               {"prefix": "pp", "auto": True}, {})
    payload = projects.export(package, include_graphs=False)
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        expect("project.json" in bundle.namelist(), "the project package has no project.json")

    # Diagnostics carry a hash per file, so a report can be proven complete.
    from h3relay import diagnostics
    bundle_bytes = diagnostics.build(package, include_prompts=False, include_graph=False)
    with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as bundle:
        names = set(bundle.namelist())
        manifest = json.loads(bundle.read("manifest.json"))
    expect({"chain.json", "events.jsonl", "environment.json", "results.json",
            "manifest.json"} <= names, "diagnostics bundle is missing files")
    expect(all(len(row["sha256"]) == 64 for row in manifest["files"]),
           "diagnostics manifest has an entry without a SHA256")

    # Events are numbered so a stream can resume where it stopped.
    scratch = os.path.join(tempfile.mkdtemp(prefix="h3r-self-"), "events")
    original = events.folder
    try:
        events.folder = lambda: _mkdir(scratch)
        written = events.log("selfcheck", "selfcheck", ok=True)
        rows = events.read("selfcheck")
        expect(bool(written) and int(written.get("seq") or 0) > 0,
               "an event was written without a sequence number")
        expect(rows and rows[-1]["event"] == "selfcheck",
               "a written event could not be read back")
    finally:
        events.folder = original
        shutil.rmtree(os.path.dirname(scratch), ignore_errors=True)

    expect(hasattr(stream, "publish") and hasattr(stream, "last_seq"),
           "the event stream has no publish/last_seq pair")


def check_notify_client() -> None:
    """The chain's events go to the socket that asked for them, or to nobody.

    ComfyUI addresses every per-prompt event to `extra_data["client_id"]` and drops
    it when no socket carries that id. Submitting under a fixed name is therefore
    invisible to the phone; the wiring below is the whole reason it can see a chain
    at all, and it is one deleted keyword away from regressing silently.
    """
    import inspect

    from h3relay import api, runner

    parameters = inspect.signature(runner.submit).parameters
    expect("client_id" in parameters, "runner.submit no longer takes the socket to notify")
    expect(runner.RELAY_FALLBACK_CLIENT, "no fallback client name for an older phone")
    source = inspect.getsource(api.create_chain)
    expect("notifyClientId" in source, "the chain body's notifyClientId is not read any more")
    expect("client_id" in inspect.signature(runner.Runner._submit_once).parameters,
           "the runner no longer carries the notified socket as far as submit()")
    expect("notifyClientId" in inspect.getsource(runner.Runner._run),
           "the runner stopped reading the chain's notified socket")


def _mkdir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def api_capabilities():
    from h3relay import api

    return list(api.CAPABILITIES)


def main() -> int:
    print("templates")
    for template_id in templates.BINDINGS:
        check_template(template_id)
    print("numbering")
    check_numbering()
    print("no deletion")
    check_no_deletion()
    print("relay gate")
    check_relay_gate()
    print("panel")
    check_panel()
    print("no token")
    check_no_token()
    print("per-segment plan")
    check_per_segment_plan()
    print("project name")
    check_project_name()
    print("chain control")
    check_chain_control()
    print("retry seed")
    check_retry_seed()

    print("routes")
    check_routes()

    print("notify client")
    check_notify_client()

    print("1.3.0 features")
    check_13_features()
    if FAILURES:
        print("\nFAILED (%d)" % len(FAILURES))
        for item in FAILURES:
            print(" -", item)
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

