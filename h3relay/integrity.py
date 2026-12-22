"""History says a prompt succeeded. That is a claim about the graph, not the file.

Every finished segment is measured once, and the result is kept beside ComfyUI's own
record rather than replacing it: `valid`, `invalid`, or `unknown` when the tools that
would answer are missing. Unknown never counts as valid, and a failed check never
triggers a re-render: the video may be perfectly fine on a machine that simply has no
ffprobe.
"""

import json
import os
import re
import subprocess
import time

from . import frame

PROBE_TIMEOUT = 90
STATUSES = ("valid", "invalid", "unknown")
_FFMPEG_VIDEO = re.compile(r"Stream #\d+:\d+.*?: Video: .*?(\d{2,5})x(\d{2,5})")
_FFMPEG_TIME = re.compile(r"Duration: (\d+):(\d+):(\d+\.\d+)")


def tools() -> dict:
    return {"ffmpeg": frame.find_tool("ffmpeg"), "ffprobe": frame.find_tool("ffprobe")}


def _probe_ffprobe(path: str) -> tuple[dict | None, str | None]:
    binary = frame.find_tool("ffprobe")
    if not binary:
        return None, "no_ffprobe"
    command = [binary, "-v", "error", "-print_format", "json",
               "-show_format", "-show_streams", path]
    try:
        done = subprocess.run(command, capture_output=True, timeout=PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except OSError:
        return None, "io_error"
    if done.returncode != 0:
        # A file ffprobe refuses is a file nothing can play; that is a verdict, not a
        # missing tool.
        return None, "undecodable"
    try:
        return json.loads(done.stdout.decode("utf-8", "replace")), None
    except ValueError:
        return None, "undecodable"


def _probe_ffmpeg(path: str) -> tuple[dict | None, str | None]:
    """ComfyUI does not always ship ffprobe; ffmpeg's own report says the same thing."""
    binary = frame.find_tool("ffmpeg")
    if not binary:
        return None, "no_tool"
    command = [binary, "-hide_banner", "-nostdin", "-i", path]
    try:
        done = subprocess.run(command, capture_output=True, timeout=PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except OSError:
        return None, "io_error"
    text = (done.stderr or b"").decode("utf-8", "replace")
    video = _FFMPEG_VIDEO.search(text)
    if not video:
        return None, "undecodable"
    seconds = 0.0
    clock = _FFMPEG_TIME.search(text)
    if clock:
        seconds = int(clock.group(1)) * 3600 + int(clock.group(2)) * 60 + float(clock.group(3))
    return {"streams": [{"codec_type": "video", "width": int(video.group(1)),
                         "height": int(video.group(2))}],
            "format": {"duration": str(seconds)}}, None


def _probe(path: str) -> tuple[dict | None, str | None]:
    data, problem = _probe_ffprobe(path)
    if data is not None:
        return data, None
    if problem == "undecodable":
        fallback, second = _probe_ffmpeg(path)
        if fallback is not None:
            return fallback, None
        if second in (None, "undecodable"):
            return None, "undecodable"
        return None, second
    return None, problem


def check(path: str | None, kind: str = "video") -> dict:
    """Measure one produced file. Never raises: a missing tool is an answer."""
    result = {"status": "unknown", "kind": kind, "checkedAt": int(time.time() * 1000),
              "reason": None, "checks": {}}
    checks = result["checks"]
    if not path:
        result.update(status="invalid", reason="no file was recorded for this segment")
        return result
    result["path"] = path
    if not os.path.isfile(path):
        checks["exists"] = False
        result.update(status="invalid", reason="the file is not on disk")
        return result
    checks["exists"] = True
    try:
        size = os.path.getsize(path)
    except OSError:
        result.update(status="unknown", reason="the file could not be measured")
        return result
    checks["bytes"] = size
    if size <= 0:
        result.update(status="invalid", reason="the file is empty")
        return result

    data, problem = _probe(path)
    if data is None:
        if problem in ("no_tool", "no_ffprobe", "timeout", "io_error"):
            # Missing or hung tools say nothing about the file.
            result.update(status="unknown", reason="the file could not be probed (%s)" % problem)
        else:
            result.update(status="invalid", reason="the file cannot be decoded")
        return result
    checks["decodable"] = True

    streams = data.get("streams") or []
    duration = 0.0
    try:
        duration = float((data.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    checks["duration"] = round(duration, 3)

    if kind == "image":
        width = height = 0
        for stream in streams:
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            if width and height:
                break
        checks["width"], checks["height"] = width, height
        if not width or not height:
            result.update(status="invalid", reason="the picture has no size")
        else:
            result["status"] = "valid"
        return result

    video = next((stream for stream in streams
                  if str(stream.get("codec_type")) == "video"), None)
    checks["videoStream"] = video is not None
    if video is None:
        result.update(status="invalid", reason="the file has no video stream")
        return result
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    checks["width"], checks["height"] = width, height
    if not width or not height:
        result.update(status="invalid", reason="the video stream has no size")
        return result
    if duration <= 0:
        result.update(status="invalid", reason="the video has no duration")
        return result
    result["status"] = "valid"
    return result


def brief(result: dict | None) -> str:
    if not isinstance(result, dict):
        return "未检查"
    status = result.get("status")
    if status == "valid":
        return "正常"
    if status == "invalid":
        return "不可用：%s" % (result.get("reason") or "未知原因")
    return "无法确认：%s" % (result.get("reason") or "缺少探测工具")
