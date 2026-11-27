"""
ComfyUI H3 Relay — server-side driver for H3 continuation chains.

The phone hands over one complete chain plan and may then be shut down: every
segment is submitted, waited on, and connected to the next by its tail frame
inside this process.

Only the four built-in H3 templates are accepted; anything else is refused, so a
chain can never run a graph this plugin was not written against.
"""

import logging
import os
import sys

logger = logging.getLogger("h3relay")

# Imported by absolute name rather than relatively: ComfyUI loads a custom node
# folder through its own loader, and a folder name containing a dash must not be
# able to decide whether this plugin starts.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from h3relay.api import register_routes
except Exception:  # pragma: no cover - import time only
    logger.exception("H3 Relay failed to import; the plugin is inactive")
else:
    try:
        register_routes()
        logger.info("H3 Relay ready")
    except Exception:
        logger.exception("H3 Relay could not register its routes")

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# The sidebar panel. Nothing in it is a node: it reads the chain records over the
# same HTTP routes the phone uses, so it can never submit work of its own.
WEB_DIRECTORY = "./web"
