"""Hardware readings from the machine ComfyUI runs on.

Everything here is optional. A server without psutil, without NVML and without
`nvidia-smi` still answers — the fields it cannot measure are simply left out,
and the client draws only what arrived. A status panel that breaks the page it
is drawn on is worse than one missing a number.

Nothing in this module raises to the caller. Every source is wrapped, and a
source that fails once is put aside instead of being retried on every poll.
"""

import shutil
import subprocess
import time
import warnings

# The panel polls a few times a minute; the machine does not change faster than
# that, and reading NVML on every request would be work for nothing.
CACHE_SECONDS = 1.5

_UNSET = object()

_cache = {"at": 0.0, "body": None}
_nvml = {"module": _UNSET}
_smi_missing = False


def sample(force: bool = False) -> dict:
    """RAM and GPU readings, cached for [CACHE_SECONDS]."""
    now = time.monotonic()
    if not force and _cache["body"] is not None and now - _cache["at"] < CACHE_SECONDS:
        return _cache["body"]
    body = {"at": int(time.time() * 1000), "ram": _ram(), "gpus": _gpus()}
    _cache["body"] = body
    _cache["at"] = now
    return body


# -- memory -------------------------------------------------------------------


def _ram():
    try:
        import psutil
    except Exception:
        return None
    try:
        memory = psutil.virtual_memory()
        return {
            "total": int(memory.total),
            # `total - available` is what a task manager shows: cached pages are
            # already counted as free, so this reads the same as the system panel.
            "used": int(memory.total - memory.available),
            "percent": round(float(memory.percent), 1),
        }
    except Exception:
        return None


# -- graphics -----------------------------------------------------------------


def _gpus() -> list:
    found = _gpus_nvml()
    if found is not None:
        return found
    return _gpus_smi() or []


def _nvml_module():
    """The NVML binding, initialised once; None when this machine has none."""
    if _nvml["module"] is not _UNSET:
        return _nvml["module"]
    module = None
    try:
        with warnings.catch_warnings():
            # `pynvml` announces its own replacement on import; that is not this
            # plugin's news to print into the server log on every start.
            warnings.simplefilter("ignore")
            import pynvml  # type: ignore

        pynvml.nvmlInit()
        module = pynvml
    except Exception:
        module = None
    _nvml["module"] = module
    return module


def _drop_nvml():
    """A handle that failed mid-read is worth one retry later, not a hard no."""
    _nvml["module"] = _UNSET


def _gpus_nvml():
    """Per-card readings, or None when NVML is not available at all."""
    nvml = _nvml_module()
    if nvml is None:
        return None
    try:
        cards = []
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            name = nvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            card = {"index": index, "name": str(name)}
            try:
                memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                card["vramTotal"] = int(memory.total)
                card["vramUsed"] = int(memory.used)
                if memory.total:
                    card["vramPercent"] = round(memory.used * 100.0 / memory.total, 1)
            except Exception:
                pass
            try:
                card["util"] = int(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:
                pass
            try:
                card["temperature"] = round(
                    float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)), 1)
            except Exception:
                pass
            cards.append(card)
        return cards
    except Exception:
        # Driver restarted, GPU removed, or a binding that lies about being
        # initialised: forget it and let the next call start over.
        _drop_nvml()
        return None


def _gpus_smi():
    """`nvidia-smi` as the fallback. One process per poll, so it is second best."""
    global _smi_missing
    if _smi_missing:
        return None
    exe = shutil.which("nvidia-smi")
    if not exe:
        _smi_missing = True
        return None
    try:
        done = subprocess.run(
            [exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
    except Exception:
        return None
    if done.returncode != 0:
        return None
    cards = []
    for index, line in enumerate((done.stdout or "").strip().splitlines()):
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        card = {"index": index, "name": parts[0] or ("GPU %d" % index)}
        try:
            card["util"] = int(float(parts[1]))
        except ValueError:
            pass
        used, total = _mib(parts[2]), _mib(parts[3])
        if total:
            card["vramTotal"] = total
            card["vramUsed"] = used
            card["vramPercent"] = round(used * 100.0 / total, 1)
        try:
            card["temperature"] = round(float(parts[4]), 1)
        except ValueError:
            pass
        cards.append(card)
    return cards or None


def _mib(text: str) -> int:
    try:
        return int(float(text) * 1024 * 1024)
    except (TypeError, ValueError):
        return 0
