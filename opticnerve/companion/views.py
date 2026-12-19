"""Conversation image sources, independent of the Pocket's motion and recording."""

from __future__ import annotations

import math
import re
import threading

from ..errors import ConfigError
from ..realtime import ToolSpec

POCKET = {"id": "pocket", "label": "Pocket", "facing": "external", "zoom_control": "camera_zoom"}
POCKET_CONTEXT = "Image source: Pocket. Motion, recording, tracking, and camera settings refer to this camera."
VIEW_TOOLS = frozenset({"vision_sources", "vision_look", "vision_route"})


def phone_source(value):
    if not isinstance(value, str) or re.fullmatch(r"phone:[A-Za-z0-9_.-]{1,64}", value) is None:
        raise ConfigError("Choose a phone camera ID from vision_sources")
    return value


def phone_zoom(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ConfigError("Phone zoom must be a positive finite number")
    return float(value)


def source_description(value):
    if not isinstance(value, dict):
        raise RuntimeError("Phone did not describe its camera")
    phone_source(value.get("id"))
    if value.get("facing") not in ("front", "back") or not isinstance(value.get("label"), str):
        raise RuntimeError("Phone returned an invalid camera description")
    low, high = phone_zoom(value.get("min_zoom")), phone_zoom(value.get("max_zoom"))
    if not low <= 1 <= high:
        raise RuntimeError("Phone returned an invalid zoom range")
    return {key: value[key] for key in ("id", "label", "facing", "min_zoom", "max_zoom")}


def view_tools():
    choice = {
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "pocket, or an exact phone camera ID from vision_sources."},
            "zoom": {
                "type": "number",
                "minimum": 0,
                "description": "Phone only: absolute zoom within that camera's range; default 1. Use camera_zoom for Pocket.",
            },
        },
        "required": ["source"],
    }
    return [
        ToolSpec(
            "vision_sources",
            "List the available front/rear phone cameras, their zoom ranges, and the current default AI view. No picture is taken.",
            {"type": "object", "properties": {}},
        ),
        ToolSpec(
            "vision_look",
            "Take one fresh glance from a selected camera without changing the default AI view. Ask the user to aim the phone when necessary. Pocket control and tracking stay connected.",
            choice,
        ),
        ToolSpec(
            "vision_route",
            "Take a fresh picture and, only on success, use this source and phone zoom for subsequent look calls in this voice session. This is on-demand vision, not continuous video. Use source=pocket to return. Pocket motion, recording, tracking and settings remain independent.",
            choice,
        ),
    ]


class Views:
    def __init__(self, camera):
        self.camera = camera
        self._source = "pocket"
        self._zoom = None
        self._revision = 0
        self._lock = threading.Lock()
        self._closed = False

    def revision(self) -> int:
        with self._lock:
            return self._revision

    def close(self):
        with self._lock:
            self._closed = True

    def default(self):
        with self._lock:
            return {"source": self._source, "zoom": self._zoom}

    def sources(self):
        result = (
            self.camera.vision_sources() if self.camera.routes_voice else {"sources": [POCKET], "phone_cameras_enabled": False}
        )
        return {**result, "default_view": self.default()}

    def capture(self, args, check):
        if not isinstance(args, dict) or set(args) - {"source", "zoom"} or "source" not in args:
            raise ConfigError("Choose a source and, for a phone camera, an optional zoom")
        source = args["source"]
        if source == "pocket":
            if "zoom" in args:
                raise ConfigError("Use camera_zoom to change Pocket zoom")
            zoom = None
        else:
            phone_source(source)
            zoom = phone_zoom(args.get("zoom", 1))
            if not self.camera.routes_voice:
                raise ConfigError("Phone cameras require the Android gateway")
        check()
        with self._lock:
            if self._closed:
                raise ConfigError("This camera conversation has ended")
        if source == "pocket":
            image, info = self.camera.picture(), {"source": POCKET}
            context = POCKET_CONTEXT
        else:
            image, info = self.camera.vision_capture(source, zoom)
            context = f"Image source: {info['source']['label']} ({source}), zoom {zoom:g}x, not mirrored. This is a phone view; Pocket movement and tracking coordinates do not apply."
        check()
        with self._lock:
            if self._closed:
                raise ConfigError("This camera conversation has ended")
            default = {"source": self._source, "zoom": self._zoom}
        return image, {**info, "default_view": default, "default_changed": False}, context

    def commit(self, result):
        """Select a captured view only after the session accepts its image under the vision lock."""
        with self._lock:
            if self._closed:
                raise ConfigError("This camera conversation has ended")
            self._source, self._zoom = result["source"]["id"], result.get("zoom")
            self._revision += 1
            return {"default_view": {"source": self._source, "zoom": self._zoom}, "default_changed": True}

    def look(self, check):
        args = self.default()
        if args["zoom"] is None:
            del args["zoom"]
        return self.capture(args, check)
