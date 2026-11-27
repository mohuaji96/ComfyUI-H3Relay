"""Tail frame extraction, matching the phone's rule exactly.

The phone steps back 150 ms from the end — a clip's very last frame is often a
fade or encoder padding — and keeps stepping back (250 / 450 / 700 ms) while the
frame reads as black. The result is scaled so its long edge is at most 1280 px.
Both numbers are part of the contract: if the two sides ever disagree, the same
chain produces a different opening frame depending on who ran it.
"""

import os
import shutil
import subprocess

BACKOFF_MS = (150, 250, 450, 700)
MAX_EDGE = 1280
BLACK_AVERAGE = 12.0
SAMPLE = 16


class FrameError(RuntimeError):
    pass


def ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if not found:
        raise FrameError("ffmpeg was not found on PATH")
    return found


def duration_seconds(path: str) -> float:
    """Length of the clip, read from ffmpeg's own report (ffprobe is not always shipped)."""
    binary = ffmpeg()
    probe = shutil.which("ffprobe")
    if probe:
        result = subprocess.run(
            [probe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=120,
        )
        try:
            value = float(result.stdout.strip())
            if value > 0:
                return value
        except ValueError:
            pass
    result = subprocess.run([binary, "-i", path], capture_output=True, text=True, timeout=120)
    for line in (result.stderr or "").splitlines():
        if "Duration:" not in line:
            continue
        stamp = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
        try:
            hours, minutes, seconds = stamp.split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        except ValueError:
            continue
    raise FrameError("could not read the clip's duration")


def _grab(path: str, position: float, out: str, extra: list[str] | None = None) -> bool:
    command = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", "%.3f" % max(0.0, position), "-i", path, "-frames:v", "1",
    ]
    if extra:
        command += extra
    command += ["-y", out]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    return result.returncode == 0 and os.path.exists(out)


def _average_brightness(path: str) -> float:
    """Mean of an intentionally tiny grey copy: enough to spot a fade-out to black."""
    binary = ffmpeg()
    command = [
        binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", path,
        "-frames:v", "1", "-vf", "scale=%d:%d,format=gray" % (SAMPLE, SAMPLE),
        "-f", "rawvideo", "-",
    ]
    result = subprocess.run(command, capture_output=True, timeout=120)
    data = result.stdout or b""
    if not data:
        return -1.0
    return sum(data) / float(len(data))


def _scratch() -> str:
    """One reusable probe file inside the plugin's own folder.

    The plugin never deletes anything, so the sample frame is overwritten in place
    instead of removed: no scratch files accumulate beside a chain's output.
    """
    from . import config

    return os.path.join(config.BASE_DIR, "tail_probe.png")


def extract_tail(video: str, out_png: str, backoffs=BACKOFF_MS, max_edge: int = MAX_EDGE) -> dict:
    """Write the tail frame to `out_png`; returns where it landed and how it was chosen."""
    if not os.path.isfile(video):
        raise FrameError("the segment's video is gone: %s" % video)
    length = duration_seconds(video)
    work = _scratch()
    chosen = None
    average = -1.0
    for back in backoffs:
        position = max(0.0, length - float(back) / 1000.0)
        if not _grab(video, position, work):
            continue
        average = _average_brightness(work)
        if average < 0:
            continue
        chosen = position
        if average >= BLACK_AVERAGE:
            break
    if chosen is None:
        raise FrameError("no readable frame at the end of the clip")
    scale = "scale='min(%d,iw)':'min(%d,ih)':force_original_aspect_ratio=decrease" % (max_edge, max_edge)
    if not _grab(video, chosen, out_png, ["-vf", scale]):
        raise FrameError("could not write the tail frame")
    return {"path": out_png, "atSeconds": round(chosen, 3), "brightness": round(average, 1), "duration": round(length, 3)}
