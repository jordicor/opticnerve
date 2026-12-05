"""Conversation-scoped view map: measured head positions, labels, and local visual checks.

Wi-Fi preview geometry is not calibrated. A place points to its source view, not
an invented 3D position or an exact pixel-to-gimbal angle. The conversation's
vision model labels the overview; no second cloud model or saved image is needed.
"""

from __future__ import annotations

import json
import math
import secrets
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

from ..errors import ConfigError
from ..mind.camera_model import POCKET3, Frame, features
from ..mind.panorama import decode, encode, is_person, parse_objects, place_kind

SCAN_PANS = (-30, 20, 70, 120, 170, 210)
SCAN_SECONDS = 60
MAP_SECONDS = 15 * 60
MAX_LABELS = 32
POSE_TOLERANCE = 3


def position(state: dict) -> tuple[float, float]:
    values = [state.get(key) for key in ("pan_degrees", "tilt_degrees")]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise RuntimeError("The camera did not report finite head angles")
    return float(values[0]), float(values[1])


def near(a: tuple, b: tuple) -> bool:
    return abs((a[0] - b[0] + 180) % 360 - 180) <= POSE_TOLERANCE and abs(a[1] - b[1]) <= POSE_TOLERANCE


def match_view(reference: bytes, current: bytes, objects: list[dict]) -> dict:
    """Check the same commanded view using C210's local SIFT landmarks, without lens geometry.

    A match is evidence of similar framing, not proof of unchanged 3D location.
    People and screens are excluded as reference anchors, as in house orientation.
    """
    import cv2
    import numpy as np

    images = [decode(reference), decode(current)]
    if images[0].shape != images[1].shape:
        return {"status": "changed", "reason": "The preview dimensions changed"}
    height, width = images[0].shape[:2]
    # POCKET3 selects the no-overlay mask only; no lens or motor calibration is used.
    (points, descriptors), (now_points, now_descriptors) = features([Frame(0, 0, 0, im) for im in images], POCKET3)
    unknown = {"status": "unknown", "reason": "Not enough broad, consistent background landmarks"}
    if descriptors is None or now_descriptors is None or min(len(descriptors), len(now_descriptors)) < 30:
        return unknown
    keep = np.ones(len(points), dtype=bool)
    for obj in objects:
        if is_person(obj["label"]) or place_kind(obj["label"]) in {"tv", "screen", "monitor"}:
            y0, x0, y1, x1 = obj["box"]
            keep &= ~(
                (points[:, 0] >= (x0 - 0.02) * width)
                & (points[:, 0] <= (x1 + 0.02) * width)
                & (points[:, 1] >= (y0 - 0.02) * height)
                & (points[:, 1] <= (y1 + 0.02) * height)
            )
    points, descriptors = points[keep], descriptors[keep]
    if len(descriptors) < 30:
        return unknown
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors, now_descriptors, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.7 * n.distance]
    if len(good) < 30:
        return unknown
    a = np.float32([points[m.queryIdx] for m in good])
    b = np.float32([now_points[m.trainIdx] for m in good])
    transform, mask = cv2.findHomography(a, b, cv2.RANSAC, width * 0.004)
    if transform is None or mask is None or int(mask.sum()) < 30:
        return unknown
    a, b = a[mask.ravel().astype(bool)], b[mask.ravel().astype(bool)]
    share = min(cv2.contourArea(cv2.convexHull(p)) for p in (a, b)) / (width * height)
    if share < 0.08 or min(np.ptp(p[:, 0]) / width for p in (a, b)) < 0.3 or min(np.ptp(p[:, 1]) / height for p in (a, b)) < 0.25:
        return unknown
    # Compare a broad grid, not just a small matching patch that could hide a moved base.
    grid = np.float32([(x * width, y * height) for y in (0.15, 0.5, 0.85) for x in (0.15, 0.5, 0.85)])
    projected = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), transform).reshape(-1, 2)
    shift = np.linalg.norm((projected - grid) / [width, height], axis=1)
    maximum = float(np.max(shift))
    return {
        "status": "matched" if math.isfinite(maximum) and maximum <= 0.06 else "changed",
        "inliers": len(a),
        "image_share": round(share, 3),
        "max_frame_shift": round(maximum, 4),
    }


@dataclass
class SceneView:
    identity: str
    head: tuple[float, float]
    jpeg: bytes
    objects: list[dict] = field(default_factory=list)


def overview(views: list[SceneView]) -> bytes:
    """Six numbered source views, with preserved aspect ratios and no guessed stitching."""
    import cv2
    import numpy as np

    width, height, header = 640, 480, 34
    canvas = np.full((2 * (height + header), 3 * width, 3), 25, np.uint8)
    for i, view in enumerate(views):
        frame = decode(view.jpeg)
        scale = min(width / frame.shape[1], height / frame.shape[0])
        frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
        top, left = (i // 3) * (height + header), (i % 3) * width
        cv2.putText(
            canvas,
            f"View {view.identity} | pan {view.head[0]:.0f} | tilt {view.head[1]:.0f}",
            (left + 8, top + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y, x = top + header, left + (width - frame.shape[1]) // 2
        canvas[y : y + frame.shape[0], x : x + frame.shape[1]] = frame
    return encode(canvas, 85)


class SceneMap:
    def __init__(self, camera):
        self.camera = camera
        self._lock = threading.RLock()
        self._generation = 0
        self._active = self._closed = False
        self._views: list[SceneView] = []
        self._places: list[dict] = []
        self._identity = ""
        self._created = 0.0
        self._origin = (0.0, 0.0)

    def cancel(self, *, close=False) -> bool:
        with self._lock:
            self._generation += 1
            self._closed |= close
            if close or self._active:
                self._clear()
            return self._active

    def admission(self) -> int:
        with self._lock:
            return self._generation

    def require_admitted(self, generation: int):
        with self._lock:
            if self._closed or generation != self._generation:
                raise ConfigError("This scene request was canceled; request a new scan or revisit")

    def _clear(self):
        self._identity = ""
        self._views.clear()
        self._places.clear()

    def expire(self):
        with self._lock:
            if self._identity and time.monotonic() - self._created > MAP_SECONDS:
                self._clear()

    def _require(self, identity: str):
        self.expire()
        if self._closed or not self._identity or identity != self._identity:
            raise ConfigError("This scene map is missing, expired, or replaced; request a new scan")

    def _begin(self):
        with self._lock:
            if self._closed or self._active:
                raise ConfigError("The scene map is closed or another scene movement is running")
            self._active = True
            return self._generation

    def _check(self, generation: int, check_vision, deadline: float):
        check_vision()
        self.require_admitted(generation)
        if time.monotonic() > deadline:
            raise RuntimeError("The scene movement exceeded its time limit; scan again from a steady support")

    def _aim(self, target, check) -> tuple[float, float]:
        check()
        result = self.camera.aim(*target)
        check()
        reached = position(result)
        if result.get("stopped") is not True or result.get("limit_reached") is True or not near(target, reached):
            raise RuntimeError("The camera did not reach the requested scan direction; no map was kept")
        return reached

    def _capture(self, target, check) -> SceneView:
        reached = self._aim(target, check)
        jpeg = self.camera.picture()
        check()
        if not near(reached, position(self.camera.status())):
            raise RuntimeError("The gimbal moved during the scan picture; keep the support still and disable tracking")
        return SceneView("", reached, jpeg)

    def scan(self, check_vision) -> tuple[dict, bytes]:
        generation = self._begin()
        deadline = time.monotonic() + SCAN_SECONDS
        check = lambda: self._check(generation, check_vision, deadline)
        with self._lock:
            self._clear()
        moving = False
        try:
            check()
            origin = position(self.camera.status())
            if abs(self.camera.zoom()["factor"] - 1) > 0.01:
                raise ConfigError("A surroundings scan needs 1x zoom; set camera_zoom to 1 first")
            if self.camera.can_track and self.camera.selfie_tracking()["enabled"]:
                raise ConfigError("Disable FT (Selfie) before scanning; it can turn toward a face during capture")
            pans = SCAN_PANS if abs(origin[0] - SCAN_PANS[0]) <= abs(origin[0] - SCAN_PANS[-1]) else SCAN_PANS[::-1]
            moving = True
            views = [self._capture((pan, 0), check) for pan in pans]
            views.sort(key=lambda view: view.head[0])
            for i, view in enumerate(views, 1):
                view.identity = str(i)
            self._aim(origin, check)
            picture = overview(views)
            check()
            with self._lock:
                check()
                self._identity = secrets.token_hex(8)
                self._created = time.monotonic()
                self._views, self._origin = views, origin
                result = self._describe()
            return {
                **result,
                "returned_to_start": True,
                "elapsed_seconds": round(time.monotonic() - (deadline - SCAN_SECONDS), 2),
                "image": "Numbered source views attached; label these with camera_tag_places. Boxes are relative to each actual photo, excluding headers and padding.",
            }, picture
        except Exception:
            if moving:
                self.camera.stop()
            raise
        finally:
            with self._lock:
                self._active = False

    def _describe(self):
        return {
            "scan_id": self._identity,
            "age_seconds": round(time.monotonic() - self._created, 1),
            "expires_after_seconds": MAP_SECONDS,
            "places": [dict(p) for p in self._places],
            "views": [
                {
                    "view_id": view.identity,
                    "pan_degrees": round(view.head[0], 1),
                    "tilt_degrees": round(view.head[1], 1),
                    "view_center_from_scan_start_degrees": round((view.head[0] - self._origin[0] + 180) % 360 - 180, 1),
                }
                for view in self._views
            ],
            "directions": "Historical view centers relative to the camera at scan start: positive right, negative left. Not object bearings, the person's right, a compass, or a walking route. Use camera_look_at_place before giving current placement advice.",
            "coverage": "Six level views over the usable pan range; not a complete 360-degree or floor survey. No distance or acoustic measurement.",
            "lifetime": "This conversation only. Clear and rescan after moving the support or changing the lens/mode.",
        }

    def read(self, *, clear: bool = False) -> dict:
        if clear:
            with self._lock:
                active = self.cancel()
                self._clear()
            if active:
                self.camera.stop()
            return {"cleared": True}
        with self._lock:
            self._require(self._identity)
            return self._describe()

    def tag(self, identity: str, entries: list) -> dict:
        if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_LABELS:
            raise ConfigError(f"Label between 1 and {MAX_LABELS} visible objects or people")
        with self._lock:
            self._require(identity)
            objects = {v.identity: [] for v in self._views}
            places, counts = [], Counter()
            for entry in entries:
                if not isinstance(entry, dict) or set(entry) != {"view_id", "label", "box_2d", "note"}:
                    raise ConfigError("Each label needs view_id, label, box_2d, and note")
                label, box, note = entry["label"], entry["box_2d"], entry["note"]
                if not isinstance(entry["view_id"], str) or entry["view_id"] not in objects:
                    raise ConfigError("A label must refer to a view of this scan")
                if (
                    not isinstance(label, str)
                    or not label.strip()
                    or len(label) > 40
                    or not isinstance(note, str)
                    or len(note) > 240
                ):
                    raise ConfigError("Labels need 1..40 characters and notes at most 240 characters")
                if (
                    not isinstance(box, list)
                    or len(box) != 4
                    or any(
                        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1000
                        for v in box
                    )
                    or box[0] >= box[2]
                    or box[1] >= box[3]
                ):
                    raise ConfigError("box_2d needs ymin, xmin, ymax, xmax within 0..1000, with positive area")
                obj = parse_objects(json.dumps([{"label": label, "box_2d": box}]))[0]
                objects[entry["view_id"]].append(obj)
                if is_person(obj["label"]):
                    continue
                counts[obj["label"]] += 1
                count = counts[obj["label"]]
                places.append(
                    {
                        "place_id": secrets.token_hex(6),
                        "name": obj["label"] + (f" {count}" if count > 1 else ""),
                        "view_id": entry["view_id"],
                        "box_2d": list(box),
                        "note": note.strip(),
                    }
                )
            for view in self._views:
                view.objects = objects[view.identity]
            self._generation += 1
            self._places = places
            return self._describe()

    def view_picture(self, identity: str, view_id: str) -> bytes:
        """The picture kept of one view of the current map, for a suggestion drawn on it."""
        with self._lock:
            self._require(identity)
            view = next((v for v in self._views if v.identity == view_id), None)
            if view is None:
                raise ConfigError("Unknown view_id; read camera_places for this scan's views")
            return view.jpeg

    def look_at(self, identity: str, place_id: str, check_vision) -> tuple[dict, bytes]:
        with self._lock:
            self._require(identity)
            place = next((p for p in self._places if p["place_id"] == place_id), None)
            if place is None:
                raise ConfigError("Unknown place_id; read camera_places before choosing a place")
            reference = next(v for v in self._views if v.identity == place["view_id"])
            generation = self._begin()
        time_limit = time.monotonic() + SCAN_SECONDS

        def check():
            self._check(generation, check_vision, time_limit)
            with self._lock:
                self._require(identity)

        moving = False
        try:
            check()
            if abs(self.camera.zoom()["factor"] - 1) > 0.01:
                raise ConfigError("Revisiting a scan needs 1x zoom; set camera_zoom to 1 first")
            if self.camera.can_track and self.camera.selfie_tracking()["enabled"]:
                raise ConfigError("Disable FT (Selfie) before revisiting a scan")
            check()
            moving = True
            current = self._capture(reference.head, check)
            evidence = match_view(reference.jpeg, current.jpeg, reference.objects)
            check()
            with self._lock:
                self._require(identity)
                if evidence["status"] != "matched":
                    self._clear()
            return {
                "ok": evidence["status"] == "matched",
                "reference_match": evidence,
                "place": dict(place),
                "pan_degrees": current.head[0],
                "tilt_degrees": current.head[1],
                "image": "Fresh current view attached; recheck the labeled object and where to stand from this image.",
                "note": "Similar framing does not prove unchanged 3D location, safe access, or better sound. Rescan after moving the support.",
                **(
                    {"error": "The old view could not be verified. The map was cleared; use the fresh image or scan again."}
                    if evidence["status"] != "matched"
                    else {}
                ),
            }, current.jpeg
        except Exception:
            if moving:
                self.camera.stop()
            raise
        finally:
            with self._lock:
                self._active = False
