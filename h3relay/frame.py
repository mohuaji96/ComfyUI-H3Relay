"""Tail frame extraction, matching the phone's rule exactly.

The phone steps back 150 ms from the end — a clip's very last frame is often a
fade or encoder padding — and keeps stepping back (250 / 450 / 700 ms) while the
frame reads as black. The result is scaled so its long edge is at most 1280 px.
Both numbers are part of the contract: if the two sides ever disagree, the same
chain produces a different opening frame depending on who ran it.

Everything that can go wrong with the external tools comes back as a [FrameError]
carrying a short `code`. The engine records that code and stops the chain: a
`TimeoutExpired` escaping from here used to leave the chain grinding at
"extracting" forever, retrying a tool that will never answer.
"""

import itertools
import os
import shutil
import subprocess

BACKOFF_MS = (150, 250, 450, 700)
MAX_EDGE = 1280
BLACK_AVERAGE = 12.0
SAMPLE = 16

# How long a single ffmpeg call may take. Probing a clip and cutting one frame are
# both cheap; anything near these numbers means the tool is wedged.
PROBE_TIMEOUT = 120
GRAB_TIMEOUT = 300


class FrameError(RuntimeError):
    """A tail frame could not be produced, with a short machine-readable `code`."""

    def __init__(self, message: str, code: str = "frame_error"):
        super().__init__(message)
        self.code = code


def _plugin_root() -> str:
    """The ComfyUI-H3Relay folder itself (h3relay/ sits inside it)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _comfy_root() -> str:
    """ComfyUI's own folder: folder_paths knows it, otherwise walk up from the plugin."""
    try:
        import folder_paths  # type: ignore
        base = getattr(folder_paths, "base_path", "") or ""
        if base:
            return base
    except Exception:
        pass
    return os.path.dirname(os.path.dirname(_plugin_root()))


def _tool_folders() -> list[str]:
    """Folders a portable install keeps ffmpeg in when it is not on PATH.

    The Windows portable (and the Aki build) ships an embedded Python next to the
    ComfyUI folder and puts ffmpeg either in `ffmpeg/bin`, inside `python_embeded`, or
    leaves it to a pip package such as `imageio-ffmpeg`. None of those are on PATH, so
    `shutil.which` alone left tail cutting broken on exactly those machines.
    """
    root = _comfy_root()
    parent = os.path.dirname(root)
    return [
        _plugin_root(),
        os.path.join(root, "ffmpeg", "bin"),
        os.path.join(root, "ffmpeg"),
        os.path.join(root, "bin"),
        os.path.join(root, "python_embeded"),
        os.path.join(root, "python_embeded", "Scripts"),
        os.path.join(root, "python_embeded", "Library", "bin"),
        os.path.join(parent, "ffmpeg", "bin"),
        os.path.join(parent, "ffmpeg"),
        os.path.join(parent, "ffmpeg", "bin", "ffmpeg"),
    ]


def find_tool(name: str) -> str:
    """Absolute path of ffmpeg/ffprobe, or "" when this machine has neither.

    Order: PATH, an explicit `H3RELAY_FFMPEG` / `H3RELAY_FFPROBE` override, the bundled
    folders, then `imageio_ffmpeg`'s own copy for ffmpeg.
    """
    found = shutil.which(name)
    if found:
        return found
    exe = name + ".exe" if os.name == "nt" else name
    override = (os.environ.get("H3RELAY_" + name.upper()) or "").strip()
    candidates = [override] if override else []
    candidates += [os.path.join(folder, exe) for folder in _tool_folders()]
    for candidate in candidates:
        try:
            if candidate and os.path.isfile(candidate):
                return candidate
        except OSError:
            continue
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg  # type: ignore
            bundled = imageio_ffmpeg.get_ffmpeg_exe()
            if bundled and os.path.isfile(bundled):
                return bundled
        except Exception:
            pass
    return ""


def ffmpeg() -> str:
    found = find_tool("ffmpeg")
    if not found:
        raise FrameError("ffmpeg was not found on PATH or in the usual bundled folders",
                         "ffmpeg_missing")
    return found


def _run(command: list[str], timeout: int, stage: str, text: bool = True):
    """subprocess.run, with every failure mode turned into a FrameError."""
    try:
        result = subprocess.run(command, capture_output=True, text=text, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise FrameError("%s timed out after %d s" % (stage, timeout), "ffmpeg_timeout")
    except FileNotFoundError:
        raise FrameError("%s could not start: the tool is missing" % stage, "ffmpeg_missing")
    except OSError as error:
        raise FrameError("%s could not start: %s" % (stage, type(error).__name__), "ffmpeg_io")
    return result


def duration_seconds(path: str) -> float:
    """Length of the clip, read from ffmpeg's own report (ffprobe is not always shipped)."""
    binary = ffmpeg()
    probe = find_tool("ffprobe")
    if probe:
        result = _run([probe, "-v", "error", "-show_entries", "format=duration",
                       "-of", "default=noprint_wrappers=1:nokey=1", path],
                      PROBE_TIMEOUT, "reading the clip's duration")
        try:
            value = float((result.stdout or "").strip())
            if value > 0:
                return value
        except ValueError:
            pass
    result = _run([binary, "-i", path], PROBE_TIMEOUT, "reading the clip's duration")
    for line in (result.stderr or "").splitlines():
        if "Duration:" not in line:
            continue
        stamp = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
        try:
            hours, minutes, seconds = stamp.split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        except ValueError:
            continue
    raise FrameError("could not read the clip's duration", "duration_unreadable")


def _grab(path: str, position: float, out: str, extra: list[str] | None = None) -> bool:
    command = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", "%.3f" % max(0.0, position), "-i", path, "-frames:v", "1",
    ]
    if extra:
        command += extra
    command += ["-y", out]
    result = _run(command, GRAB_TIMEOUT, "cutting a frame")
    return result.returncode == 0 and os.path.exists(out)


_GREY_SAMPLE = ["-vf", "scale=%d:%d,format=gray" % (SAMPLE, SAMPLE), "-f", "rawvideo"]


def _average_brightness(path: str) -> float:
    """Mean of an intentionally tiny grey copy: enough to spot a fade-out to black.

    A `.gray` sample written by the probe (`_grab(..., _GREY_SAMPLE)`) is already
    16×16 raw grey bytes: summing them here saves a second ffmpeg start per candidate
    position. Older PNG samples still go through ffmpeg as before.
    """
    if path.endswith(".gray"):
        try:
            with open(path, "rb") as handle:
                data = handle.read(SAMPLE * SAMPLE)
        except OSError:
            return -1.0
        if not data:
            return -1.0
        return sum(data) / float(len(data))
    binary = ffmpeg()
    command = [
        binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", path,
        "-frames:v", "1", "-vf", "scale=%d:%d,format=gray" % (SAMPLE, SAMPLE),
        "-f", "rawvideo", "-",
    ]
    result = _run(command, PROBE_TIMEOUT, "measuring the frame's brightness", text=False)
    data = result.stdout or b""
    if not data:
        return -1.0
    return sum(data) / float(len(data))


_PROBE_SEQUENCE = itertools.count(1)


def _probe_dir() -> str:
    """The one folder this module is ever allowed to remove anything from."""
    from . import config

    return os.path.join(config.BASE_DIR, ".probe")


def _scratch() -> str:
    """A probe file of this extraction's own, inside the plugin's folder.

    One shared name was a race: the loop's automatic extraction and a manual one for a
    different chain could run at the same time, and the second overwrite made the
    brightness that decided where to cut come from the other video. The chosen moment
    was then wrong — a fade-out read as a bright frame.

    The caller removes it when it is done with it, so nothing accumulates.
    """
    return os.path.join(_probe_dir(), "%d-%d.gray" % (os.getpid(), next(_PROBE_SEQUENCE)))


def _drop(path: str) -> None:
    """Removes a probe file — this module's own, in its own folder.

    The path check is not decoration: this is the only place outside the user's delete
    button that unlinks anything, and it must never be reachable for a video.
    """
    if os.path.dirname(path) != _probe_dir():
        return
    try:
        os.remove(path)
    except OSError:
        return
    try:
        os.rmdir(_probe_dir())
    except OSError:
        pass  # Another extraction still has its own file in there.


def extract_tail(video: str, out_png: str, backoffs=BACKOFF_MS, max_edge: int = MAX_EDGE) -> dict:
    """Write the tail frame to `out_png`; returns where it landed and how it was chosen."""
    if not os.path.isfile(video):
        raise FrameError("the segment's video is gone: %s" % video, "video_missing")
    length = duration_seconds(video)
    work = _scratch()
    try:
        os.makedirs(os.path.dirname(work), exist_ok=True)
        chosen = None
        average = -1.0
        for back in backoffs:
            position = max(0.0, length - float(back) / 1000.0)
            # One ffmpeg start per candidate: it writes the tiny grey sample itself,
            # instead of cutting a full frame and measuring it with a second process.
            if not _grab(video, position, work, _GREY_SAMPLE):
                continue
            average = _average_brightness(work)
            if average < 0:
                continue
            chosen = position
            if average >= BLACK_AVERAGE:
                break
    finally:
        _drop(work)
    if chosen is None:
        raise FrameError("no readable frame at the end of the clip", "no_frame")
    scale = "scale='min(%d,iw)':'min(%d,ih)':force_original_aspect_ratio=decrease" % (max_edge, max_edge)
    if not _grab(video, chosen, out_png, ["-vf", scale]):
        raise FrameError("could not write the tail frame", "tail_write_failed")
    return {"path": out_png, "atSeconds": round(chosen, 3), "brightness": round(average, 1), "duration": round(length, 3)}
