"""The four built-in H3 templates, and exactly which cell each parameter lives in.

The templates are shipped next to the plugin, so the server always runs the graph
this plugin was written against. Their node ids differ from one another (the
frames template keeps its prompt in a `CR Text` node, the Turbo pair in a
`PrimitiveStringMultiline`), which is why each one carries its own small map
instead of a generic search. `check()` proves every mapped cell still exists, so
a template edited by hand fails loudly at startup instead of mid-chain.
"""

import hashlib
import json
import os

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")

# family: how the tail frame is attached for the next segment.
#   frames — a LoadImage wired into the core's first_frame socket
#   guide  — a LoadImage wired into ref_image_0 behind MiniMaxH3AddGuide
#   refs   — appended into the next free ref_images.ref_image_N socket
#
# relay: whether a chain may run on this template at all. A chain is defined by
# continuing from the previous segment's tail, and the app only offers 连拍模式 in
# 参考生视频 — those are the two `refs` templates. The other two are still accepted
# as ordinary single submissions by the app's own queue; what they must not do is
# pretend to be a chain the app can never produce.
BINDINGS = {
    "ttv_h3_mobile_frames": {
        "family": "frames",
        "relay": False,
        "core": "947",
        "core_class": "MiniMaxH3ImageToVideo",
        "prompt": ("941", "text"),
        "resolution": "953",
        "duration": ("942", "value"),
        "steps": ("925", "steps"),
        "seed": ("943", "seed"),
        "prefix": ("930", "filename_prefix"),
        "fps": ("930", "frame_rate"),
        "end_loader": "933",
    },
    "itv_h3_mobile_r2v": {
        "family": "refs",
        "relay": True,
        "core": "136",
        "core_class": "MiniMaxH3ReferenceToVideo",
        # What the core node declares (`ref_images … max 9`). The template wires all
        # nine here; the Turbo one wires six, and the missing three are added on use.
        "ref_capacity": 9,
        "prompt": ("886", "text"),
        "resolution": "955",
        "duration": ("887", "value"),
        "steps": ("124", "steps"),
        "seed": ("910", "seed"),
        "prefix": ("908", "filename_prefix"),
        "fps": ("908", "frame_rate"),
    },
    "itv_h3_mobile_r2v_turbo": {
        "family": "refs",
        "relay": True,
        "core": "151:11",
        "core_class": "MiniMaxH3ReferenceToVideo",
        # Wired: ref_image_1..6 only. The node still takes nine, so a segment needing
        # more gets the extra loaders added for it.
        "ref_capacity": 9,
        "prompt": ("2", "value"),
        "resolution": "20",
        "duration": ("17", "value"),
        "steps": ("24", "steps"),
        "seed": ("59", "seed"),
        "prefix": ("73", "value"),
        "fps": None,
    },
    "itv_h3_mobile_guide_turbo": {
        "family": "guide",
        "relay": False,
        "core": "151:11",
        "core_class": "MiniMaxH3ReferenceToVideo",
        "prompt": ("2", "value"),
        "resolution": "20",
        "duration": ("17", "value"),
        "steps": ("24", "steps"),
        "seed": ("59", "seed"),
        "prefix": ("73", "value"),
        "fps": None,
        "end_loader": "190",
    },
}

_cache: dict[str, dict] = {}


def template_path(template_id: str) -> str:
    return os.path.join(TEMPLATE_DIR, template_id + ".json")


def load(template_id: str) -> dict:
    """The stored template document: `{name, modes, nodes}` (nodes are API shaped)."""
    if template_id in _cache:
        return _cache[template_id]
    with open(template_path(template_id), "r", encoding="utf-8") as handle:
        doc = json.load(handle)
    if "nodes" not in doc:
        raise ValueError("template %s has no nodes map" % template_id)
    _cache[template_id] = doc
    return doc


def nodes(template_id: str) -> dict:
    return load(template_id)["nodes"]


def digest(template_id: str) -> str:
    """Content fingerprint of the graph only, so an edit to the file is detectable."""
    payload = json.dumps(nodes(template_id), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def check(template_id: str) -> list[str]:
    """Every mapped cell that is missing or unreadable, by name. Empty means usable."""
    problems: list[str] = []
    binding = BINDINGS.get(template_id)
    if binding is None:
        return ["no binding"]
    try:
        graph = nodes(template_id)
    except Exception as error:
        return ["template unreadable: %s" % error]

    core = graph.get(binding["core"])
    if not isinstance(core, dict):
        problems.append("core %s missing" % binding["core"])
    elif core.get("class_type") != binding["core_class"]:
        problems.append("core %s is %s" % (binding["core"], core.get("class_type")))

    for label in ("prompt", "duration", "steps", "seed", "prefix", "fps"):
        cell = binding.get(label)
        if not cell:
            continue
        node = graph.get(cell[0])
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict) or cell[1] not in inputs:
            problems.append("%s cell %s.%s missing" % (label, cell[0], cell[1]))

    resolution = graph.get(binding.get("resolution") or "")
    inputs = resolution.get("inputs") if isinstance(resolution, dict) else None
    if not isinstance(inputs, dict) or "aspect_ratio" not in inputs:
        problems.append("resolution node %s missing" % binding.get("resolution"))

    if binding["family"] in ("frames", "guide") and not entry_loader(binding, graph):
        problems.append("start image loader unreachable")
    return problems


def supported() -> dict[str, str]:
    """Template id -> digest, for the templates that pass `check()`."""
    out: dict[str, str] = {}
    for template_id in BINDINGS:
        try:
            if not check(template_id):
                out[template_id] = digest(template_id)
        except Exception:
            continue
    return out


def relay_capable(template_id: str) -> bool:
    """Whether a chain — a run that continues from the previous tail — is allowed here."""
    binding = BINDINGS.get(template_id)
    return bool(binding and binding.get("relay"))


def relay_supported() -> dict[str, str]:
    """The subset the phone may hand a chain to: reference-to-video only."""
    return {template_id: value for template_id, value in supported().items()
            if relay_capable(template_id)}


def ref_capacity(core_class: str, fallback: int = 0) -> int:
    """How many reference pictures the core node itself accepts.

    The node declares it (`COMFY_AUTOGROW_V3 … max 9`), and that is the real limit; a
    template only decides how many sockets it happens to wire in advance. Counting the
    wires instead would report 6 for the Turbo template and quietly forbid the three
    pictures the node would have taken.
    """
    try:
        import nodes  # type: ignore

        declaration = None
        for section in ("required", "optional"):
            found = (nodes.NODE_CLASS_MAPPINGS[core_class].INPUT_TYPES().get(section) or {}).get("ref_images")
            if found:
                declaration = found
                break
        if isinstance(declaration, (list, tuple)) and len(declaration) > 1:
            limit = int((declaration[1] or {}).get("max") or 0)
            if limit > 0:
                return max(limit, fallback)
    except Exception:
        pass
    return fallback


def ref_slot_count(template_id: str) -> int:
    """How many reference pictures a chain may use on this template.

    A segment that continues from the previous one spends the last of them on the tail
    frame, so its own pictures may only fill the rest. The phone needs the number to
    refuse a chain at submission instead of discovering it mid-run.
    """
    binding = BINDINGS.get(template_id)
    if not binding or not binding.get("core"):
        return 0
    try:
        wired = len(ref_loaders(nodes(template_id), binding["core"]))
    except Exception:
        wired = 0
    return ref_capacity(binding["core_class"], fallback=binding.get("ref_capacity") or wired)


def entry_loader(binding: dict, graph: dict | None = None) -> str | None:
    """The LoadImage that supplies the opening picture.

    Found by following the core's own wire: `first_frame` on the image-to-video
    core, `ref_images.ref_image_0` behind the guide core. A renumbered template
    therefore keeps working without touching this map.
    """
    if graph is None:
        graph = nodes_for(binding)
    core = graph.get(binding["core"]) or {}
    inputs = core.get("inputs") or {}
    for key in ("first_frame", "ref_images.ref_image_0"):
        link = inputs.get(key)
        if isinstance(link, list) and link:
            node = graph.get(str(link[0]))
            if isinstance(node, dict) and node.get("class_type") in ("LoadImage", "LoadImageOutput"):
                return str(link[0])
    return None


def nodes_for(binding: dict) -> dict:
    for template_id, candidate in BINDINGS.items():
        if candidate is binding:
            return nodes(template_id)
    raise KeyError("binding not registered")


def ref_loaders(graph: dict, core_id: str) -> dict[int, str]:
    """`ref_image_N` socket index -> LoadImage node id, read from the core's wires."""
    core = graph.get(core_id) or {}
    out: dict[int, str] = {}
    for key, link in (core.get("inputs") or {}).items():
        if not key.startswith("ref_images.ref_image_"):
            continue
        suffix = key.rsplit("_", 1)[-1]
        if not suffix.isdigit() or not isinstance(link, list) or not link:
            continue
        node = graph.get(str(link[0]))
        if isinstance(node, dict) and node.get("class_type") in ("LoadImage", "LoadImageOutput"):
            out[int(suffix)] = str(link[0])
    return out
