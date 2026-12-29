"""Turning one stored template into the graph for one segment.

Every write lands on a cell the binding declares. Nothing is searched for at run
time and nothing is invented: the phone decided the wording, the size and the
seeds; this module only puts them where the template keeps them.

A caller-built graph is checked before a chain is accepted, not when its segment
comes up. The two things that used to slip through were a tail placeholder parked
on a socket nothing reads (so the segment silently started from the template's
sample picture) and a graph whose only saver wrote a still image (so the chain
waited for a video that was never going to appear).
"""

import copy
import os
import re

from . import config, templates

SAFE_PREFIX = re.compile(r"[\\/:*?\"<>|\s]+")

# Where the caller wants the previous segment's last frame, when it brings its own
# graph. It cannot name a socket — that is the caller's template, not ours — so it
# writes this string in the image slot and the real filename is swapped in at run time.
TAIL_PLACEHOLDER = "h3relay_tail"

# Loaders whose `image` input is a filename. A placeholder anywhere else is a string
# in a text box, not a picture, and filling it in would do nothing.
IMAGE_LOADERS = ("LoadImage", "LoadImageOutput")

# Savers the engine can actually read a video back from: `runner.VIDEO_SUFFIXES`
# decides which file it picks, and a still image is not one of them.
VIDEO_OUTPUTS = ("VHS_VideoCombine", "SaveVideo", "SaveWebM")
IMAGE_OUTPUTS = ("SaveImage", "VHS_SaveImageS3", "SaveImageS3")

# Savers that turn the folder part of `folder/prefix` into a real subfolder of output/.
# Both hand the prefix to ComfyUI's save-path helper, which splits the directory off; the
# two built-in template savers are in this set. A saver outside it keeps the flat name, so a
# third-party node that takes the prefix as a plain file name is never handed a slash.
SUBFOLDER_SAVERS = frozenset({"VHS_VideoCombine", "SaveVideo"})

# Custom saver nodes are recognised by what their class name says instead of a closed
# list: a workflow built around a newer video saver (SaveVideoH264, a fork's
# VideoCombine …) writes an .mp4 the engine can read, yet the old fixed list refused the
# whole chain with "no video output". Names that say image / audio / preview / animated
# are never read back as a video, and only a node with `filename_prefix` can be a saver.
_VIDEO_NAME_WORDS = ("video", "movie", "webm", "mp4")
_SAVE_NAME_WORDS = ("save", "combine", "export", "write", "encode", "output", "render")
_NOT_VIDEO_NAME_WORDS = ("image", "audio", "sound", "preview", "load", "decode",
                         "animated", "gif", "webp", "frame")

# Nodes that turn pictures into the H3 conditioning. A tail frame that does not reach
# one of these is a picture loaded for nobody: the segment runs, and starts from
# whatever the graph already had.
CONDITION_NODES = ("MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo",
                   "MiniMaxH3AddGuide")

# Inputs on those nodes that carry pictures.
CONDITION_INPUT_PREFIXES = ("ref_images.", "image", "start_image", "end_image", "images")

# The most reference pictures any H3 core takes; used only when a template is missing
# its own binding entry.
MAX_REF_SLOTS = 9

# How one segment continues from the one before it. The phone picks one per segment and
# writes it into that segment's params; a chain that does not say is the original
# behaviour — the previous segment's last frame.
TRANSITION_AUTO = "auto_tail"
TRANSITION_NONE = "no_tail"
TRANSITION_MANUAL = "manual_video"
TRANSITIONS = (TRANSITION_AUTO, TRANSITION_NONE, TRANSITION_MANUAL)


def transition_of(step: dict) -> str:
    """The continuation mode this segment asks for, defaulting to the original one."""
    params = step.get("params") if isinstance(step, dict) else None
    if not isinstance(params, dict):
        return TRANSITION_AUTO
    value = params.get("transition")
    return value if value in TRANSITIONS else TRANSITION_AUTO


class PlanError(ValueError):
    pass


def output_nodes(body: dict) -> list[dict]:
    """Nodes that write a file.

    Recognised by class first — `filename_prefix` alone is not proof of what a node
    does, and a custom node may carry one without saving anything this engine can read.
    The prefix stays as a fallback so an unknown but obvious saver is not ignored.
    """
    found = []
    known = VIDEO_OUTPUTS + IMAGE_OUTPUTS
    for node in body.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        kind = str(node.get("class_type") or "").split("//")[0]
        if kind in known or "filename_prefix" in inputs:
            found.append(node)
    return found


def is_video_output(node: dict) -> bool:
    """True when this node is a video saver the engine can pick a file back from."""
    if not isinstance(node, dict):
        return False
    kind = str(node.get("class_type") or "").split("//")[0]
    if kind in VIDEO_OUTPUTS:
        return True
    inputs = node.get("inputs")
    if not isinstance(inputs, dict) or "filename_prefix" not in inputs:
        return False
    name = kind.lower()
    if any(bad in name for bad in _NOT_VIDEO_NAME_WORDS):
        return False
    return any(word in name for word in _VIDEO_NAME_WORDS) and any(
        word in name for word in _SAVE_NAME_WORDS)


def _video_outputs(body: dict) -> list[dict]:
    return [node for node in output_nodes(body) if is_video_output(node)]


def _image_slots(body: dict) -> list[tuple[str, str, dict]]:
    """(node id, input name, node) for every image-loader socket in the graph."""
    found = []
    for node_id, node in body.items():
        if not isinstance(node, dict):
            continue
        if str(node.get("class_type") or "") not in IMAGE_LOADERS:
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict) and "image" in inputs:
            found.append((str(node_id), "image", node))
    return found


def edges(body: dict) -> list[tuple[str, str, str]]:
    """(source node, input name on the target, target node) for every link."""
    out = []
    for target_id, node in body.items():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for key, value in inputs.items():
            if (isinstance(value, list) and len(value) == 2
                    and isinstance(value[0], (str, int)) and not isinstance(value[0], bool)):
                out.append((str(value[0]), str(key), str(target_id)))
    return out


def downstream(body: dict, start: str) -> list[tuple[str, str, str]]:
    """Every link reachable from `start`, breadth first. Cycles are visited once."""
    links = edges(body)
    seen = {str(start)}
    frontier = [str(start)]
    found = []
    while frontier:
        node_id = frontier.pop(0)
        for source, key, target in links:
            if source != node_id:
                continue
            found.append((source, key, target))
            if target not in seen:
                seen.add(target)
                frontier.append(target)
    return found


def _reaches_condition(body: dict, node_id: str) -> bool:
    """True when this picture loader feeds a node that conditions the H3 model."""
    for _source, key, target in downstream(body, node_id):
        node = body.get(target)
        if not isinstance(node, dict):
            continue
        kind = str(node.get("class_type") or "").split("//")[0]
        if kind not in CONDITION_NODES:
            continue
        if any(key.startswith(prefix) for prefix in CONDITION_INPUT_PREFIXES):
            return True
    return False


def apply_prefix(body: dict, prefix: str, folder: str = "") -> dict:
    """Puts the chain's own prefix on every saver, the way the template path does.

    A caller-built graph keeps whatever prefix that caller left in it, so its files
    would be named after someone else's chain while the record says otherwise. The
    number is not appended here — `segment_prefix` already carries it. With a `folder`
    the prefix becomes `folder/prefix` for the savers that make a subfolder of it;
    any other saver keeps the plain prefix.
    """
    graph = copy.deepcopy(body)
    for node in output_nodes(graph):
        node["inputs"]["filename_prefix"] = placed_prefix(prefix, folder, node)
    return graph


def _core_nodes(body: dict) -> list[str]:
    return [
        str(node_id) for node_id, node in body.items()
        if isinstance(node, dict) and str(node.get("class_type") or "").split("//")[0] in CONDITION_NODES
    ]


def _reaches_video(body: dict, start: str) -> bool:
    """True when a video saver sits downstream of this node."""
    for _source, _key, target in downstream(body, start):
        node = body.get(target)
        if not isinstance(node, dict):
            continue
        if is_video_output(node):
            return True
    return False


def has_placeholder(body: dict) -> bool:
    """True when any socket in this graph still carries the tail placeholder."""
    return any(
        value == TAIL_PLACEHOLDER
        for node in body.values() if isinstance(node, dict)
        for value in (node.get("inputs") or {}).values()
    )


def precheck(body: dict, index: int, start_image: str | None = None,
             transition: str = TRANSITION_AUTO) -> list[str]:
    """Reasons this graph cannot be run as segment [index]; empty when it can.

    Checked when the chain is accepted rather than when the segment comes up: a graph
    that will be refused at segment five should not cost four segments first.

    `transition` is how the caller says this segment continues from the previous one.
    Only [TRANSITION_AUTO] hands the previous frame over at run time; the other two
    carry their own opening picture (or none), so demanding a placeholder from them
    refused a chain the phone had every right to build.
    """
    problems = []
    if not isinstance(body, dict) or not body:
        return ["the graph is empty"]
    for node_id, node in body.items():
        if not isinstance(node, dict):
            problems.append("node %s is not an object" % node_id)
            continue
        if not isinstance(node.get("class_type"), str) or not node.get("class_type"):
            problems.append("node %s has no class_type (the workflow may be truncated, or "
                            "a custom node is missing)" % node_id)
        if not isinstance(node.get("inputs"), dict):
            problems.append("node %s has no inputs" % node_id)
        if len(problems) >= 3:
            return problems
    if not output_nodes(body):
        problems.append("no node writes a file, so the segment would produce nothing")
        return problems
    videos = _video_outputs(body)
    if not videos:
        savers = ", ".join(sorted({str(node.get("class_type")) for node in output_nodes(body)}))
        problems.append("no video output: this chain needs a video saver such as %s, and "
                        "the graph only has %s" % (" / ".join(VIDEO_OUTPUTS), savers or "nothing"))
        return problems
    if len(videos) > 1:
        # Two savers both get the chain's prefix, so the chain would have two videos for
        # one segment and no rule for which one continues it. Refused here: picking one
        # silently is how a later segment starts from the wrong frame.
        names = ", ".join(sorted({str(node.get("class_type")) for node in videos}))
        problems.append("the graph writes %d videos (%s); a segment must produce exactly one"
                        % (len(videos), names))

    marks = [
        (node_id, key)
        for node_id, key, _ in _image_slots(body)
        for value in (body[node_id]["inputs"].get(key),)
        if value == TAIL_PLACEHOLDER
    ]
    stray = [
        (node_id, key)
        for node_id, node in body.items()
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict)
        for key, value in node["inputs"].items()
        if value == TAIL_PLACEHOLDER and (str(node_id), key) not in marks
    ]
    if stray:
        where = ", ".join("%s.%s" % pair for pair in stray[:3])
        problems.append("%s only works in the image input of %s; found it in %s"
                        % (TAIL_PLACEHOLDER, " / ".join(IMAGE_LOADERS), where))
    if len(marks) > 1:
        problems.append("%d %s slots: the previous frame is one picture, so exactly one "
                        "slot may carry it" % (len(marks), TAIL_PLACEHOLDER))
    if index > 1 and transition == TRANSITION_AUTO and not marks:
        problems.append("segment %d has no %s slot in an image loader for the previous "
                        "tail frame" % (index, TAIL_PLACEHOLDER))
    if index > 1 and transition != TRANSITION_AUTO and marks:
        # The opposite of the rule above: a segment that asked not to continue from the
        # previous frame must not carry a socket waiting to be filled with one.
        problems.append("segment %d says %s but still carries %s"
                        % (index, transition, TAIL_PLACEHOLDER))
    if index == 1 and marks and not start_image:
        # Nothing precedes the first segment, so a placeholder in it has nothing to be
        # filled from. Left alone it travelled to ComfyUI as a literal filename.
        problems.append("segment 1 carries %s but the project gives it no starting "
                        "picture" % TAIL_PLACEHOLDER)
    for node_id, key in marks:
        # A placeholder in a loader that feeds nothing the model reads would be filled in
        # and then ignored: the segment would run from whatever that socket already had.
        if not _reaches_condition(body, node_id):
            problems.append("%s.%s carries %s but does not feed %s, so the previous frame "
                            "would be ignored" % (node_id, key, TAIL_PLACEHOLDER,
                                                  " / ".join(CONDITION_NODES)))

    # Connectivity, without hard-coding a model class: a saver with nothing upstream
    # waits for a video that no node was ever going to produce. When the graph does name
    # an H3 node, that node must also reach the saver — otherwise the model runs and its
    # result goes nowhere.
    links = edges(body)
    if links:
        incoming = {(target, key) for _source, key, target in links}
        for node_id, node in body.items():
            if node not in videos:
                continue
            inputs = node.get("inputs") or {}
            if not any((str(node_id), str(key)) in incoming for key in inputs):
                problems.append("the video saver has nothing connected to it, so it would "
                                "write nothing")
                break
    cores = _core_nodes(body)
    if cores and not any(_reaches_video(body, core) for core in cores):
        problems.append("the H3 model node does not reach the video saver, so the graph "
                        "would save nothing it generates")

    for node_id, key, node in _image_slots(body):
        value = node["inputs"].get(key)
        if not isinstance(value, str) or value == TAIL_PLACEHOLDER:
            continue
        reason = outside_input(value)
        if reason:
            problems.append("%s.%s: %s" % (node_id, key, reason))
            break
    return problems


def outside_input(name: str) -> str | None:
    """Why `name` cannot be read from the server's input folder, or None when it can."""
    folder = config.input_dir()
    if not folder:
        return "the server's input folder is not known"
    if not isinstance(name, str) or not name:
        return "the picture name is empty"
    if "\x00" in name:
        return "the picture name contains a null byte"
    candidate = name.replace("\\", "/")
    if os.path.isabs(candidate) or candidate.startswith("/") or re.match(r"^[A-Za-z]:", candidate):
        return "%s is an absolute path; pictures are named relative to the input folder" % name
    root = os.path.realpath(folder)
    target = os.path.realpath(os.path.join(root, candidate))
    if target != root and not target.startswith(root + os.sep):
        return "%s points outside the input folder" % name
    if not os.path.isfile(target):
        if os.path.isdir(target):
            return "%s is a folder, not a picture" % name
        return "%s is not in the server's input folder" % name
    return None


def inject_tail(body: dict, filename: str) -> dict:
    """Puts the previous tail frame wherever the caller left `h3relay_tail`.

    A caller-built graph carries its own model, LoRA stack and advanced scalars, none
    of which this plugin can infer, so the opening picture is the only cell it must
    fill. A graph with no placeholder is refused rather than run: the segment would
    otherwise start from whatever the caller happened to leave in that socket.
    """
    graph = copy.deepcopy(body)
    filled = 0
    for node in graph.values():
        if not isinstance(node, dict) or str(node.get("class_type") or "") not in IMAGE_LOADERS:
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key, value in list(inputs.items()):
            if value == TAIL_PLACEHOLDER:
                inputs[key] = filename
                filled += 1
    if not filled:
        raise PlanError("the graph has no %s placeholder in an image loader for the "
                        "previous tail frame" % TAIL_PLACEHOLDER)
    return graph


def sanitize(raw: str, limit: int = 40) -> str:
    cleaned = SAFE_PREFIX.sub("_", (raw or "").strip()).strip("_.")
    return cleaned[:limit]


MAX_FOLDER_DEPTH = 3


def project_folder(numbering: dict) -> str:
    """The output subfolder this chain's videos are kept in, or "" for a flat chain.

    Only chains accepted from 1.3.16 on carry `folder`. A chain that was already
    running when the plugin was upgraded has none, so its remaining segments keep
    landing beside its earlier ones instead of the project moving mid-run.

    Since 1.3.17 the folder names up to three levels — series, chapter, project — and
    each level is sanitised on its own, so a slash inside one name can never add a
    level the phone did not ask for.
    """
    numbering = numbering or {}
    raw = numbering.get("folder")
    if not raw:
        return ""
    parts = [sanitize(piece) for piece in str(raw).split("/")]
    parts = [piece for piece in parts if piece]
    if not parts:
        return ""
    return "/".join(parts[:MAX_FOLDER_DEPTH])


def placed_prefix(prefix: str, folder: str, node: dict | None = None) -> str:
    """`folder/prefix` when this saver makes a subfolder of it, else the plain prefix.

    The file name stays the chain's segment prefix in both cases, so finding a video
    again by name and reading it back are unchanged; only the saver that understands
    a directory gets one.
    """
    if not folder or not prefix:
        return prefix
    kind = str((node or {}).get("class_type") or "").split("//")[0]
    if kind not in SUBFOLDER_SAVERS:
        return prefix
    return "%s/%s" % (folder, prefix)


def segment_prefix(numbering: dict, index: int, attempt: str | None = None) -> str:
    """`h3_seq` + segment number, the same shape the phone writes.

    A chain whose files cannot be told apart is a chain you cannot hand back: the
    numbering is part of the contract, not a cosmetic detail. A re-run appends its
    attempt id, so the second take cannot land on the first one's file names and the
    old video stays exactly where the record says it is.
    """
    numbering = numbering or {}
    auto = bool(numbering.get("auto", True))
    base = sanitize(numbering.get("prefix") or "")
    if not auto:
        name = base or "h3"
    else:
        number = "%02d" % max(1, min(99, index))
        name = ("%s_%s" % (base, number)) if base else ("h3_seq_" + number)
    tag = sanitize(str(attempt or ""), limit=8)
    if tag and tag != "a001":
        name = "%s_%s" % (name, tag)
    return name


def _inputs(graph: dict, node_id: str) -> dict:
    node = graph.get(node_id)
    if not isinstance(node, dict):
        raise PlanError("node %s is missing from the template" % node_id)
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        raise PlanError("node %s has no inputs" % node_id)
    return inputs


def apply_resolution(graph: dict, binding: dict, params: dict) -> None:
    width, height = params.get("width"), params.get("height")
    if width and height:
        # Literal pixels on the core node replace the selector's math, which is how
        # an exact size survives a template that computes width from a megapixel box.
        core = _inputs(graph, binding["core"])
        core["width"] = int(width)
        core["height"] = int(height)
        return
    selector = _inputs(graph, binding["resolution"])
    ratio = params.get("ratio")
    if ratio:
        selector["aspect_ratio"] = ratio
    megapixels = params.get("megapixels")
    if megapixels:
        selector["megapixels"] = max(0.1, min(16.0, float(megapixels)))
    multiple = params.get("multiple")
    if multiple and "multiple" in selector:
        selector["multiple"] = max(8, min(128, int(multiple)))


def apply_common(graph: dict, binding: dict, prompt: str, params: dict,
                 seed, prefix: str, folder: str = "") -> None:
    cell = binding["prompt"]
    _inputs(graph, cell[0])[cell[1]] = prompt

    if seed is not None:
        cell = binding["seed"]
        _inputs(graph, cell[0])[cell[1]] = int(seed)

    cell = binding["prefix"]
    value = prefix
    # In two templates the cell is the saver's own input; in the Turbo pair it is a string
    # node the saver reads through a switch. Looking at the savers in the graph covers both.
    if folder and any(str((node.get("class_type") or "")).split("//")[0] in SUBFOLDER_SAVERS
                      for node in output_nodes(graph)):
        value = "%s/%s" % (folder, prefix)
    _inputs(graph, cell[0])[cell[1]] = value

    seconds = params.get("seconds")
    if seconds:
        cell = binding["duration"]
        _inputs(graph, cell[0])[cell[1]] = float(seconds)

    steps = params.get("steps")
    if steps:
        cell = binding["steps"]
        _inputs(graph, cell[0])[cell[1]] = max(1, min(10000, int(steps)))

    fps = params.get("fps")
    if fps and binding.get("fps"):
        cell = binding["fps"]
        _inputs(graph, cell[0])[cell[1]] = max(1, min(120, int(fps)))

    apply_resolution(graph, binding, params)


def attach_start(graph: dict, binding: dict, filename: str, references=None,
                 segment: int = 1, transition: str = TRANSITION_AUTO) -> str:
    """Point the opening picture at `filename`; returns a note about how it was attached.

    `frames` and `guide` templates own a single start loader, so the tail simply
    takes its place. `refs` templates describe the opening through reference
    sockets: the user's pictures keep their order and the tail is appended right
    after them, so `<Picture n>` means the same thing on every segment.

    A segment that asked for `no_tail` or `manual_video` gets no tail appended: its
    opening picture is whatever the caller put in its own reference list.
    """
    family = binding["family"]

    if family in ("frames", "guide"):
        loader = templates.entry_loader(binding, graph)
        if not loader:
            raise PlanError("the template has no reachable start-image loader")
        if not filename:
            # A chain that starts from text alone: cut the opening picture instead of
            # leaving the template's sample in place.
            _inputs(graph, binding["core"]).pop("first_frame", None)
            _inputs(graph, binding["core"]).pop("ref_images.ref_image_0", None)
            return "text only"
        _inputs(graph, loader)["image"] = filename
        return "start image replaced"

    core_inputs = _inputs(graph, binding["core"])
    wired = templates.ref_loaders(graph, binding["core"])
    if not wired:
        raise PlanError("the template has no reachable reference sockets")

    wanted = [item for item in (references or []) if item]
    if segment > 1 and transition == TRANSITION_AUTO:
        # The rule the chain rests on: the tail is always the last picture.
        wanted = wanted + [filename]

    capacity = templates.ref_capacity(binding["core_class"], fallback=binding.get("ref_capacity") or len(wired))
    if len(wanted) > capacity:
        raise PlanError("this template accepts %d reference pictures; the chain needs %d"
                        % (capacity, len(wanted)))

    # Sockets are renumbered to 0,1,2… in picture order rather than kept as the
    # template happened to number them. The core reads them by number, so a gap left by
    # a template (Turbo skips ref_image_0 and stops at 6) would put a later picture —
    # the tail — ahead of an earlier one. Picture order is the contract; socket numbers
    # are only how it is spelled.
    loaders = [wired[slot] for slot in sorted(wired)]
    for position, picture in enumerate(wanted):
        if position < len(loaders):
            node_id = loaders[position]
            _inputs(graph, node_id)["image"] = picture
        else:
            # The node would take this picture, but the template never wired a loader
            # for it. Add one: a plain LoadImage, the class the wired slots already use,
            # under an id no template node can collide with.
            node_id = "h3relay_ref_%d" % position
            graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": picture}}
        core_inputs["ref_images.ref_image_%d" % position] = [node_id, 0]

    # Every socket past the pictures this segment uses is cut from this copy only, so a
    # template's sample picture never rides along as an extra reference.
    for key in [name for name in core_inputs if name.startswith("ref_images.ref_image_")]:
        suffix = key.rsplit("_", 1)[-1]
        if not suffix.isdigit() or int(suffix) >= len(wanted):
            core_inputs.pop(key, None)
    for node_id in loaders:
        if _unreferenced(graph, node_id):
            graph.pop(node_id, None)
    tail = 1 if (segment > 1 and transition == TRANSITION_AUTO) else 0
    return "references: %d + tail" % (len(wanted) - tail)


def _unreferenced(graph: dict, node_id: str) -> bool:
    for node in graph.values():
        for value in (node.get("inputs") or {}).values():
            if isinstance(value, list) and value and str(value[0]) == node_id:
                return False
    return True


AUDIO_SOCKET = "ref_audios."
AUDIO_LOADERS = ("VHS_LoadAudioUpload",)


def drop_reference_audio(graph: dict, binding: dict) -> None:
    """Cut the reference-audio sockets and the loaders behind them.

    The templates keep three microphone sockets wired to file loaders whose only
    value is a placeholder — `{{audio}}` — because the desktop graph lets you drop a
    recording in. A chain never does: it carries text and pictures, so those sockets
    have to go. Leaving them in is not cosmetic: the placeholder is not a file, so
    validation fails, and ComfyUI then skips the video node that depends on the same
    node, which is how a segment can "finish" in a tenth of a second with no video.
    """
    core = _inputs(graph, binding["core"])
    sockets = [key for key in core if key.startswith(AUDIO_SOCKET)]
    for key in sockets:
        core.pop(key, None)
    if not sockets:
        return

    still_used = set()
    for node in graph.values():
        for value in (node.get("inputs") or {}).values():
            if isinstance(value, list) and value:
                still_used.add(str(value[0]))
    for node_id in [key for key, node in graph.items() if node.get("class_type") in AUDIO_LOADERS]:
        if node_id not in still_used:
            graph.pop(node_id, None)


def build(template_id: str, prompt: str, params: dict, seed, prefix: str,
          start_image: str, references=None, segment: int = 1,
          transition: str = TRANSITION_AUTO, folder: str = "") -> dict:
    binding = templates.BINDINGS[template_id]
    graph = copy.deepcopy(templates.nodes(template_id))
    attach_start(graph, binding, start_image, references, segment, transition)
    drop_reference_audio(graph, binding)
    apply_common(graph, binding, prompt, params, seed, prefix, folder)
    return graph
