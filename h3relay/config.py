"""Where the plugin keeps its own state.

There is no token. ComfyUI itself asks for no login: anything that can open its
address can already queue any workflow, read every output and install nodes. A
token on top of that closed nothing, so this plugin does not pretend otherwise —
one switch (`enabled`) turns its own routes off if that is ever wanted.

Nothing here touches ComfyUI's outputs. The plugin never deletes a file, so a
chain's videos stay exactly where the save node put them.
"""

import json
import os
import shutil
import tempfile

CONFIG_NAME = "config.json"
CHAINS_DIR = "chains"
# Keys earlier versions wrote for the token gate. They are dropped on sight so an
# old config does not suggest a lock that no longer exists.
LEGACY_KEYS = ("token", "panelOpen")


def _base_dir() -> str:
    """ComfyUI's user directory when available, else a folder beside this package."""
    try:
        import folder_paths  # type: ignore

        root = folder_paths.get_user_directory()
    except Exception:
        root = os.path.join(tempfile.gettempdir(), "comfyui")
    path = os.path.join(root, "h3relay")
    os.makedirs(path, exist_ok=True)
    return path


BASE_DIR = _base_dir()
CHAINS_PATH = os.path.join(BASE_DIR, CHAINS_DIR)
os.makedirs(CHAINS_PATH, exist_ok=True)
CONFIG_PATH = os.path.join(BASE_DIR, CONFIG_NAME)


def _read_config() -> dict:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return {}
    except Exception:
        # A broken config must not take the plugin down; defaults are written below.
        return {}


def _write_config(data: dict) -> None:
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)


def load() -> dict:
    data = _read_config()
    changed = False
    for key in LEGACY_KEYS:
        if key in data:
            data.pop(key)
            changed = True
    if "enabled" not in data:
        data["enabled"] = True
        changed = True
    if changed:
        _write_config(data)
    return data


def enabled() -> bool:
    return bool(load().get("enabled", True))


def input_dir() -> str:
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_input_directory()
    except Exception:
        return ""


def output_dir() -> str:
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_output_directory()
    except Exception:
        return ""


def disk_free_bytes() -> int:
    """Free space on the disk that holds ComfyUI's outputs."""
    path = output_dir()
    if not path or not os.path.isdir(path):
        return -1
    try:
        return shutil.disk_usage(path).free
    except Exception:
        return -1
