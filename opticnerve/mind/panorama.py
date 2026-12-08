"""A panorama of the house: still frames at known head positions, the things in them, and a picture.

A quick scan covers two rows around eye level. A full scan covers the head's entire pan and tilt
travel, including the ceiling and floor. Both keep one still frame of the camera's main stream
(1920x1080) at each stop: a frame counts
as still only once the picture stops moving (pictures.fresh_frame), because the camera reports
where it was sent, not where it is. Where each frame really looks comes from the camera model and
the frames themselves (camera_model.refine_poses).

A vision model (the plan's gpt-6.2-sol by default) boxes the things a guardian cares about in each
frame, and the people. A thing's box becomes a direction (yaw and pitch, degrees) through the
camera model and its frame's pose, and a head position (pan, tilt) to turn to, so the pet can look
at "the sofa" by name; the same thing seen from two stops is merged into one place. Labeling the
original frames one by one finds all 18 hand-marked things of a test scan within about a degree,
against two thirds when the model gets the stitched panorama, and a little less with undistorted
frames (panorama lab, 2026-11-20).

People are kept: the pet keeps the house all the time, and a person is part of what it sees. A
stop where someone was in view is marked for a recheck (RECHECK_MINUTES later, then less and less
often): when nobody is there any more, that stop alone is taken again, so the reference shows
what the person hid. The pet notes in its diary that someone was in view, never who.

A scan keeps a reference for the light it was made in: "day" (lit, color) and "night" (the
camera's infrared gray image). Changes are only measured against the reference of the same
light, so a night check compares infrared with infrared and a chair that fell shows as a change,
not the whole picture turning gray. Every scan names the places again (the house may stay in
infrared by day too): a place is a direction, the same in any light.

Kept in <bridge home>/house/panorama/ (asked for by the owner):
  tile_<day|night>_<n>.jpg     the still frame of each stop (1920x1080)
  panorama_<day|night>.jpg     the stitched picture with the places drawn (for people to look at)
  panorama.json                the source of truth: the camera model, the places (name, label,
                               direction, head position, ranges, interest), and per light the stops
                               (head position, how it was reached, pose, the boxes of things and
                               people) and the rechecks still due

Panorama.change_at() tells how much a stop changed since its reference (edges, so the light level
matters little): the pet checks its places at night or after a noise and shows the brain the
before and after.
"""

from __future__ import annotations

import base64
import json
import math
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..ai_json import parse_ai_json
from ..config import parse_instant
from ..errors import ConfigError
from ..files import write_atomic
from ..launcher import cli_name
from .camera_model import CameraModel, Frame, Pose, approaches, box_directions, refine_poses, yaw_gap
from .house import house_dir

PANORAMA_DIR = "panorama"
PANORAMA_FILE = "panorama.json"
PANORAMA_VERSION = 3
# A reference per light the camera sees in (frame_light); "dark" frames show nothing worth keeping.
REFERENCES = {"lit": "day", "night-vision": "night"}
# Adjacent views retain enough shared detail for pose refinement in both directions.
SCAN_OVERLAP = 0.35
SCAN_PANS = (-1.0, -0.7, -0.4, -0.1, 0.2, 0.5, 0.8, 1.0)
SCAN_TILTS = (0.0, -0.45)
SCAN_COVERAGES = ("quick", "full")
SCAN_SPEED = 0.6
# Still frames come from the main stream at full size; four a second are enough to see them settle.
STILL_SIZE = (1920, 1080)
STILL_FPS = 4.0
TILE_QUALITY = 90
# Frames go to the labeler at the size the model looks at anyway.
LABEL_SIZE = (1366, 768)
LABEL_MODEL = "gpt-6.2-sol"
LABEL_EFFORT = "low"
LABEL_WORKERS = 4
MAX_OBJECTS = 24
# Two boxes of the same kind of thing from two stops, closer than this (yaw, pitch degrees), are one place. Each
# frame is labeled on its own, so one thing gets different labels ("sofa", "sectional sofa"): the kind is the
# last word of the label, singular, with a few synonyms.
MERGE_DEGREES = (20.0, 6.0)
# A big thing seen whole from one stop and in part from another: its centers differ, but the smaller box lies
# mostly inside the larger one (this share of its area, in degrees).
MERGE_OVERLAP = 0.6
KIND_SYNONYMS = {
    "couch": "sofa",
    "sectional": "sofa",
    "television": "tv",
    "shelves": "shelf",
    "doorway": "door",
    "children": "child",
    "women": "woman",
    "men": "man",
}
# Boxes of these kinds are people: never places, and a stop they are in is checked again later.
PERSON_KINDS = frozenset({"person", "people", "man", "woman", "child", "boy", "girl", "human"})
# Minutes to wait before each recheck of a stop someone was in; after the last one it waits for the next scan.
RECHECK_MINUTES = (10, 20, 40, 80)
# How worth watching each kind of thing is (0..3), for the pet's idle looks; unknown labels get 1.
INTEREST = {
    "door": 3,
    "front door": 3,
    "passage": 3,
    "hallway": 3,
    "doorway": 3,
    "sofa": 3,
    "couch": 3,
    "bed": 2,
    "chair": 2,
    "table": 2,
    "desk": 2,
    "window": 2,
    "tv": 2,
    "screen": 2,
    "kitchen counter": 2,
    "stove": 2,
    "refrigerator": 1,
    "microwave": 1,
    "shelf": 1,
    "lamp": 1,
    "plant": 1,
    "wall": 0,
    "ceiling": 0,
}
LABEL_INSTRUCTIONS = (
    "You map a home for a small pet that lives in a pan-tilt camera. In the picture, box the things of the home a "
    "house guardian would want to know where they are: doors, windows, passages to other rooms, sofas, chairs, "
    "tables, desks, beds, TVs and screens, lamps, plants, shelves, kitchen counters and appliances. Box every person "
    'too, labeled "person" (only that: never who they are). Answer ONLY a JSON list, at most 24 items: '
    '[{"label": "short English name, lowercase", "box_2d": [ymin, xmin, ymax, xmax]}] with coordinates normalized '
    "0-1000. An empty list when there is nothing."
)


@dataclass(frozen=True)
class Tile:
    """One stop of a scan: where the head was sent, how the pan got there, the still frame, its light, the
    faces in it and where the camera said the head stood (a C200 reports where it is, in whole degrees; a
    C210 repeats where it was sent)."""

    pan: float
    tilt: float
    jpeg: bytes
    light: str
    approach: int = 0
    faces: int = 0
    reached: Optional[Tuple[float, float]] = None

    def head(self) -> Tuple[float, float]:
        """The best known head position of the frame: where it stood, else where it was sent."""
        return self.reached if self.reached is not None else (self.pan, self.tilt)


@dataclass
class StopResult:
    """A labeled stop of a scan: its tile, pose and the boxes of things and people in it."""

    tile: Tile
    pose: Pose
    nudge: Tuple[float, float]
    things: List[Dict[str, Any]] = field(default_factory=list)
    persons: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def people(self) -> int:
        return max(self.tile.faces, len(self.persons))


def _vision() -> Tuple[Any, Any]:
    from ..pet.senses import require_vision

    return require_vision()


def decode(data: bytes) -> Any:
    cv2, np = _vision()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("A panorama frame could not be decoded")
    return image


def encode(image: Any, quality: int = TILE_QUALITY) -> bytes:
    from ..pet.pictures import jpeg

    return jpeg(image, quality)


class StillCamera:
    """The camera's main stream during a scan: full-resolution frames, taken only once the picture is
    still (the head's motion state comes from the body). A context manager; the stream is closed after."""

    def __init__(self, config: Any, body: Any):
        self.config = config
        self.body = body
        self._stream: Any = None

    def __enter__(self) -> "StillCamera":
        from ..body import FrameStream

        if self.config.is_usb_camera:
            self._stream = self.body.frames()
            return self
        width, height = STILL_SIZE
        self._stream = FrameStream(
            self.config, self.body.video_source, STILL_FPS, width, height, camera_stream=self.config.rtsp_stream
        )
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._stream is not None and not self.config.is_usb_camera:
            self._stream.close()
        self._stream = None

    def frames(self) -> Any:
        if self._stream is None:
            raise RuntimeError("The still camera is not open")
        return self._stream

    def moving(self) -> bool:
        return self.body.moving()

    def seconds_since_motion(self) -> float:
        return self.body.seconds_since_motion()

    def position(self) -> Tuple[float, float]:
        return self.body.position()

    def still(self) -> Any:
        from ..pet.pictures import fresh_frame

        return fresh_frame(self)[1]


def capture_stop(camera: Any, pan: float, tilt: float, approach: int, detector: Optional[Callable[[Any], Sequence[Any]]]) -> Tile:
    """The still frame where the head stands (sent to pan, tilt), its light, the faces in it and where the camera says
    the head is."""
    from .loop import frame_light

    cv2, _ = _vision()
    frame = camera.still()
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    faces = len(detector(small)) if detector is not None else 0
    light, _ = frame_light(encode(small))
    reached = camera.position()
    return Tile(pan=pan, tilt=tilt, jpeg=encode(frame), light=light, approach=approach, faces=faces, reached=reached)


def scan_stops(
    start_pan: float,
    model: CameraModel = CameraModel(),
    *,
    coverage: str = "quick",
) -> List[Tuple[float, float]]:
    """Quick: the usual two rows. Full: all travel in a serpentine grid sized by this lens."""
    from .stitch import frame_window

    if coverage not in SCAN_COVERAGES:
        raise ValueError(f"Scan coverage must be one of {SCAN_COVERAGES}; got {coverage!r}")
    if coverage == "quick":
        pans = SCAN_PANS if start_pan <= 0 else tuple(reversed(SCAN_PANS))
        reference = CameraModel()
        tilts = [max(-1.0, min(1.0, model.head_position(0, reference.head_angles(0, t)[1])[1])) for t in SCAN_TILTS]
        return [(pan, tilts[0]) for pan in pans] + [(pan, tilts[1]) for pan in reversed(pans)]
    left, right, top, bottom = frame_window(model, Pose(0, 0), *STILL_SIZE)
    pan_intervals = math.ceil(2 * abs(model.pan_deg) / ((left - right) * (1 - SCAN_OVERLAP)))
    low, high = model.tilt_limits
    tilt_intervals = math.ceil((high - low) * abs(model.tilt_deg) / ((top - bottom) * (1 - SCAN_OVERLAP)))
    pans = [-1 + 2 * i / pan_intervals for i in range(pan_intervals + 1)]
    if start_pan > 0:
        pans.reverse()
    tilts = [high - (high - low) * i / tilt_intervals for i in range(tilt_intervals + 1)]
    return [(pan, tilt) for row, tilt in enumerate(tilts) for pan in (pans if row % 2 == 0 else reversed(pans))]


def scan_approaches(stops: Sequence[Tuple[float, float]], start_pan: float) -> List[int]:
    """How the pan reaches each stop of a scan that starts at ``start_pan``."""
    return approaches(stops, start_pan)


def scan_light(tiles: Sequence[Tile]) -> str:
    """The light most stops of a scan were taken in ("lit", "night-vision" or "dark")."""
    if not tiles:
        raise ValueError("a scan without frames has no light")
    return Counter(tile.light for tile in tiles).most_common(1)[0][0]


def parse_objects(raw: str) -> List[Dict[str, Any]]:
    """Labels and boxes (0..1, ymin xmin ymax xmax) from a model answer; invalid items are dropped."""
    data = parse_ai_json(raw)
    if not isinstance(data, list):
        raise ValueError("the object detection answer must be a JSON list")
    objects: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("label"), str):
            continue
        box = item.get("box_2d") or item.get("box")
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            continue
        y0, x0, y1, x1 = (min(1000.0, max(0.0, float(v))) / 1000.0 for v in box)
        if y1 <= y0 or x1 <= x0:
            continue
        objects.append({"label": " ".join(item["label"].lower().split())[:40], "box": [y0, x0, y1, x1]})
    return objects[:MAX_OBJECTS]


def interest_of(label: str) -> int:
    if label in INTEREST:
        return INTEREST[label]
    for key, value in INTEREST.items():
        if key in label:
            return value
    return 1


def place_kind(label: str) -> str:
    """What kind of thing a label names: "sliding glass doors" and "door" are both a door."""
    word = label.split()[-1] if label.split() else label
    if word in KIND_SYNONYMS:
        return KIND_SYNONYMS[word]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return KIND_SYNONYMS.get(word, word)


def is_person(label: str) -> bool:
    return place_kind(label) in PERSON_KINDS or label in PERSON_KINDS


def _clamp(value: float, limits: Tuple[float, float] = (-1.0, 1.0)) -> float:
    return max(limits[0], min(limits[1], value))


def place_of(
    model: CameraModel, pose: Pose, obj: Dict[str, Any], width: int, height: int, seen_from: Sequence[float]
) -> Dict[str, Any]:
    """A boxed thing as a place: its direction and ranges (degrees) and the head position to look at it."""
    center, corners = box_directions(model, pose, obj["box"], width, height)
    yaw, pitch = float(center[0]), float(center[1])
    # Corners unwrapped around the center, so a box across +-180 degrees keeps its real width.
    yaws = sorted(yaw + ((float(c[0]) - yaw + 180.0) % 360.0 - 180.0) for c in corners)
    pitches = sorted([pitch, *(float(c[1]) for c in corners)])
    pan, tilt = model.head_position(yaw, pitch)
    y0, x0, y1, x1 = obj["box"]
    return {
        "label": obj["label"],
        "yaw": round(yaw, 2),
        "pitch": round(pitch, 2),
        "yaw_range": [round(yaws[0], 2), round(yaws[-1], 2)],
        "pitch_range": [round(pitches[0], 2), round(pitches[-1], 2)],
        "pan": round(_clamp(pan), 3),
        "tilt": round(_clamp(tilt, model.tilt_limits), 3),
        "interest": interest_of(obj["label"]),
        "seen_from": [seen_from[0], seen_from[1]],
        # Nearer the middle of its frame, the better the box: kept when two stops see the same thing.
        "_centered": abs((x0 + x1) / 2.0 - 0.5) + abs((y0 + y1) / 2.0 - 0.5),
    }


def overlap_share(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """How much of the smaller of two places' boxes lies inside the other (0..1, in degrees; b is moved
    by whole turns next to a, so boxes on both sides of +-180 degrees compare)."""
    turns = (b["yaw"] - a["yaw"] + 180.0) % 360.0 - 180.0 - (b["yaw"] - a["yaw"])
    b_yaws = [yaw + turns for yaw in b["yaw_range"]]
    width = min(a["yaw_range"][1], b_yaws[1]) - max(a["yaw_range"][0], b_yaws[0])
    height = min(a["pitch_range"][1], b["pitch_range"][1]) - max(a["pitch_range"][0], b["pitch_range"][0])
    if width <= 0 or height <= 0:
        return 0.0
    areas = [
        (place["yaw_range"][1] - place["yaw_range"][0]) * (place["pitch_range"][1] - place["pitch_range"][0]) for place in (a, b)
    ]
    return width * height / max(min(areas), 1e-9)


def same_thing(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Two boxes from different stops of one kind, with close centers or one mostly inside the other."""
    if a["seen_from"] == b["seen_from"] or place_kind(a["label"]) != place_kind(b["label"]):
        return False
    close = yaw_gap(a["yaw"], b["yaw"]) <= MERGE_DEGREES[0] and abs(a["pitch"] - b["pitch"]) <= MERGE_DEGREES[1]
    return close or overlap_share(a, b) >= MERGE_OVERLAP


def merge_places(candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One place per thing (the best-centered box wins), named "door", "door 2"... from left to right.

    Only boxes from different stops merge: two boxes in one frame are two things, however close."""
    kept: List[Dict[str, Any]] = []
    for place in sorted(candidates, key=lambda item: item["_centered"]):
        duplicate = any(same_thing(place, other) for other in kept)
        if not duplicate:
            kept.append(place)
    # Yaw grows to the left: left to right as in the picture.
    kept.sort(key=lambda item: (-item["yaw"], -item["pitch"]))
    counts: Dict[str, int] = {}
    places = []
    for place in kept:
        counts[place["label"]] = counts.get(place["label"], 0) + 1
        number = counts[place["label"]]
        entry = {key: value for key, value in place.items() if not key.startswith("_")}
        entry["name"] = place["label"] if number == 1 else f"{place['label']} {number}"
        places.append(entry)
    return places


def plan_labeler(model: str = LABEL_MODEL, effort: str = LABEL_EFFORT) -> Callable[[bytes], List[Dict[str, Any]]]:
    """Boxes from the ChatGPT plan (needs 'opticnerve chatgpt login')."""
    from .brain import ChatGPTMind

    brain = ChatGPTMind(model, effort)

    def label(jpeg: bytes) -> List[Dict[str, Any]]:
        return parse_objects(brain.think(LABEL_INSTRUCTIONS, "Box the things of this home.", [base64.b64encode(jpeg).decode()]))

    return label


def label_images(images: Sequence[Any], labeler: Callable[[bytes], List[Dict[str, Any]]]) -> List[List[Dict[str, Any]]]:
    """The labeler's boxes for every frame, sent at LABEL_SIZE (boxes are relative, so they fit any size)."""
    cv2, _ = _vision()
    pictures = [encode(cv2.resize(image, LABEL_SIZE, interpolation=cv2.INTER_AREA), 88) for image in images]
    with ThreadPoolExecutor(max_workers=LABEL_WORKERS, thread_name_prefix="tapo-panorama-label") as pool:
        return list(pool.map(labeler, pictures))


def split_boxes(objects: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(things, people) of a frame's boxes."""
    things = [obj for obj in objects if not is_person(obj["label"])]
    persons = [obj for obj in objects if is_person(obj["label"])]
    return things, persons


def places_of(model: CameraModel, stops: Sequence[StopResult]) -> List[Dict[str, Any]]:
    candidates = []
    for stop in stops:
        width, height = STILL_SIZE
        for obj in stop.things:
            candidates.append(place_of(model, stop.pose, obj, width, height, (stop.tile.pan, stop.tile.tilt)))
    return merge_places(candidates)


def map_scan(
    tiles: Sequence[Tile], labeler: Callable[[bytes], List[Dict[str, Any]]], model: CameraModel
) -> Tuple[List[StopResult], List[Dict[str, Any]], Dict[str, Any]]:
    """(stops, places, report): the poses of a scan's frames refined from their overlaps, every frame
    labeled, the things turned into places."""
    images = [decode(tile.jpeg) for tile in tiles]
    frames = [Frame(*tile.head(), tile.approach, image) for tile, image in zip(tiles, images)]
    refined = refine_poses(frames, model)
    answers = label_images(images, labeler)
    stops = []
    for tile, frame, objects in zip(tiles, frames, answers):
        things, persons = split_boxes(objects)
        assert frame.pose is not None
        stops.append(StopResult(tile, frame.pose, frame.nudge, things, persons))
    return stops, places_of(model, stops), refined


def panorama_picture(model: CameraModel, stops: Sequence[StopResult], places: Sequence[Dict[str, Any]]) -> bytes:
    from .stitch import draw_places, render

    image, canvas = render(model, [(decode(stop.tile.jpeg), stop.pose) for stop in stops])
    return encode(draw_places(image, canvas, places), 88)


def edge_change(before_jpeg: bytes, after_frame: Any) -> Any:
    """Per-pixel change mask (0/1, 90x160) between a stop's stored frame and a new one, by edges."""
    cv2, np = _vision()

    def edges(image: Any) -> Any:
        gray = cv2.cvtColor(cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        return cv2.dilate(cv2.Canny(gray, 60, 160), np.ones((3, 3), np.uint8))

    before = cv2.imdecode(np.frombuffer(before_jpeg, np.uint8), cv2.IMREAD_COLOR)
    return (cv2.absdiff(edges(before), edges(after_frame)) > 0).astype(np.uint8)


def _stop_record(index: int, stop: StopResult, file: str) -> Dict[str, Any]:
    return {
        "index": index,
        "pan": stop.tile.pan,
        "tilt": stop.tile.tilt,
        "approach": stop.tile.approach,
        "reached": [round(value, 4) for value in stop.tile.head()],
        "yaw": round(stop.pose.yaw, 3),
        "pitch": round(stop.pose.pitch, 3),
        "nudge": [round(stop.nudge[0], 3), round(stop.nudge[1], 3)],
        "file": file,
        "light": stop.tile.light,
        "faces": stop.tile.faces,
        "people": stop.people,
        "things": stop.things,
        "persons": stop.persons,
    }


def _stop_result(record: Dict[str, Any], jpeg: bytes) -> StopResult:
    tile = Tile(
        record["pan"], record["tilt"], jpeg, record["light"], record["approach"], record["faces"], tuple(record["reached"])
    )
    return StopResult(tile, Pose(record["yaw"], record["pitch"]), tuple(record["nudge"]), record["things"], record["persons"])


class Panorama:
    """The stored panorama: the camera model, places by name, the stops of each light's reference,
    rechecks of the stops someone was in, change checks. Thread-safe reads."""

    def __init__(self, model: CameraModel, camera: str):
        """The panorama of ``camera`` (its house_dir), made with ``model``: its measured model."""
        self.folder = house_dir(camera) / PANORAMA_DIR
        self.path = self.folder / PANORAMA_FILE
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = self._load(model)
        self.orientation: Dict[str, Any] = {"status": "unchecked"}

    def _load(self, model: CameraModel) -> Dict[str, Any]:
        path = self.path
        if not path.exists():
            return {
                "version": PANORAMA_VERSION,
                "camera": model.to_dict(),
                "places_captured": None,
                "places_light": None,
                "places": [],
                "references": {},
            }
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(
                f"Invalid panorama {path}: not JSON ({exc}). Erase it ('house clear --yes') and scan again."
            ) from exc
        if not isinstance(data, dict) or data.get("version") != PANORAMA_VERSION:
            raise ConfigError(
                f"The panorama {path} was made by another version (expected {PANORAMA_VERSION}). "
                f"Erase it ('{cli_name()} house clear --yes') and scan again."
            )
        if data.get("camera") != model.to_dict():
            raise ConfigError(
                f"The panorama {path} was made with another camera model than this camera's (OPTICNERVE_CAMERA_MODEL or "
                '"model" in its cameras.json profile): its places would point elsewhere. Erase it '
                f"('{cli_name()} house clear --yes', with --camera NAME for a profile) and scan again."
            )
        return data

    @property
    def exists(self) -> bool:
        """True once a scan was kept."""
        with self._lock:
            return self._data["places_captured"] is not None

    def model(self) -> CameraModel:
        with self._lock:
            return CameraModel.from_dict(self._data["camera"])

    def save_scan(
        self,
        stops: Sequence[StopResult],
        places: Sequence[Dict[str, Any]],
        refined: Dict[str, Any],
        now: datetime,
        coverage: str = "quick",
    ) -> Dict[str, Any]:
        """Store a scan as the reference of its light (and the stops with people as rechecks due), and its
        places as the places of the house."""
        light = scan_light([stop.tile for stop in stops])
        if coverage not in SCAN_COVERAGES:
            raise ValueError(f"Invalid scan coverage: {coverage!r}")
        if light not in REFERENCES:
            raise ValueError(f"a {light} scan is not kept (too dark to see anything)")
        slug = REFERENCES[light]
        when = now.isoformat(timespec="minutes")
        with self._lock:
            data = json.loads(json.dumps(self._data))
            model = CameraModel.from_dict(data["camera"])
        data["places"] = list(places)
        data["places_captured"] = when
        data["places_light"] = light
        self.folder.mkdir(parents=True, exist_ok=True)
        prefix = f"tile_{slug}_full_" if coverage == "full" else f"tile_{slug}_"
        records = []
        for index, stop in enumerate(stops):
            name = f"{prefix}{index}.jpg"
            write_atomic(self.folder / name, stop.tile.jpeg)
            records.append(_stop_record(index, stop, name))
        first_wait = timedelta(minutes=RECHECK_MINUTES[0])
        data["references"][light] = {
            "captured": when,
            "coverage": coverage,
            "stops": records,
            "refined": refined,
            "rechecks": [
                {"stop": record["index"], "noted": when, "tries": 0, "due": (now + first_wait).isoformat(timespec="seconds")}
                for record in records
                if record["people"]
            ],
        }
        picture = panorama_picture(model, stops, data["places"])
        write_atomic(self.folder / f"panorama_{slug}.jpg", picture)
        if self.orientation["status"] == "misaligned":
            # A new placement cannot inherit references from the old one, in either light.
            data["references"] = {light: data["references"][light]}
            data["full_references"] = {}
        if coverage == "full":
            data.setdefault("full_references", {})[light] = data["references"][light]
            write_atomic(self.folder / f"panorama_{slug}_full.jpg", picture)
        self._write(data)
        self.orientation = {"status": "matched", "reason": "Map captured at the current placement"}
        # Retain the last full scan when a quick scan refreshes the usual view.
        kept = {
            r["file"]
            for refs in (data["references"], data.get("full_references", {}))
            for ref in refs.values()
            for r in ref["stops"]
        }
        for old in self.folder.glob("tile_*.jpg"):
            if old.name not in kept:
                old.unlink()
        pictures = {f"panorama_{REFERENCES[light]}.jpg" for light in data["references"]}
        pictures.update(f"panorama_{REFERENCES[light]}_full.jpg" for light in data.get("full_references", {}))
        for old in self.folder.glob("panorama_*.jpg"):
            if old.name not in pictures:
                old.unlink()
        return data

    def _write(self, data: Dict[str, Any]) -> None:
        for light, ref in data["references"].items():
            if ref.get("coverage") == "full":
                data.setdefault("full_references", {})[light] = ref
        write_atomic(self.path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
        with self._lock:
            self._data = data

    def places(self) -> List[Dict[str, Any]]:
        if self.orientation["status"] == "misaligned":
            return []
        with self._lock:
            return [dict(place) for place in self._data["places"]]

    def place(self, name: str) -> Optional[Dict[str, Any]]:
        wanted = " ".join(str(name).lower().split())
        places = self.places()
        exact = [place for place in places if place["name"] == wanted]
        if exact:
            return exact[0]
        by_label = [place for place in places if place["label"] == wanted]
        return by_label[0] if by_label else None

    def captured(self) -> Optional[str]:
        """When the places were named."""
        with self._lock:
            return self._data["places_captured"]

    def references(self) -> Dict[str, Optional[str]]:
        """When each reference was made: {"day": iso or None, "night": iso or None}."""
        with self._lock:
            refs = self._data["references"]
            return {slug: (refs[light]["captured"] if light in refs else None) for light, slug in REFERENCES.items()}

    def full_references(self) -> Dict[str, Optional[str]]:
        with self._lock:
            refs = self._data.get("full_references", {})
            return {slug: refs[light]["captured"] if light in refs else None for light, slug in REFERENCES.items()}

    def locate(self, jpeg: bytes, position: Tuple[float, float], light: str) -> Dict[str, Any]:
        """Check the current view against room landmarks, locally. No motion or image upload."""
        from .orientation import locate

        with self._lock:
            refs = [self._data["references"].get(light), self._data.get("full_references", {}).get(light)]
            stops = {s["file"]: dict(s) for ref in refs if ref for s in ref["stops"]}
        if not stops:
            self.orientation = {"status": "unmapped", "reason": "No reference for the current lighting"}
        else:
            self.orientation = locate(
                decode(jpeg), position, self.model(), list(stops.values()), lambda s: decode(self.stop_jpeg(s))
            )
        return dict(self.orientation)

    def reference_captured(self, light: str) -> Optional[str]:
        with self._lock:
            reference = self._data["references"].get(light)
            return None if reference is None else reference["captured"]

    def stops(self, light: str) -> List[Dict[str, Any]]:
        """The stops of the reference made in ``light`` (empty when there is none)."""
        with self._lock:
            reference = self._data["references"].get(light)
            return [dict(stop) for stop in (reference or {}).get("stops", [])]

    def stop_jpeg(self, stop: Dict[str, Any]) -> bytes:
        return (self.folder / stop["file"]).read_bytes()

    # --- people and rechecks --------------------------------------------------------------------

    def rechecks(self, light: str) -> List[Dict[str, Any]]:
        with self._lock:
            reference = self._data["references"].get(light)
            return [dict(item) for item in (reference or {}).get("rechecks", [])]

    def due_recheck(self, light: str, now: datetime) -> Optional[Dict[str, Any]]:
        """The stop of ``light``'s reference most overdue for a recheck (someone was in view), or None."""
        due = [(when, item) for item in self.rechecks(light) if (when := parse_instant(item["due"], self.path)) <= now]
        if not due:
            return None
        item = min(due, key=lambda pair: pair[0])[1]
        return {**self.stops(light)[item["stop"]], "recheck": item}

    def recheck_failed(self, light: str, index: int, now: datetime) -> Optional[str]:
        """Someone is still there: the next try later, or none after the last (the next scan sees it).
        Returns when the next try is due, or None."""
        with self._lock:
            data = json.loads(json.dumps(self._data))
        reference = data["references"][light]
        item = next(entry for entry in reference["rechecks"] if entry["stop"] == index)
        item["tries"] += 1
        if item["tries"] >= len(RECHECK_MINUTES):
            reference["rechecks"] = [entry for entry in reference["rechecks"] if entry["stop"] != index]
            due = None
        else:
            due = (now + timedelta(minutes=RECHECK_MINUTES[item["tries"]])).isoformat(timespec="seconds")
            item["due"] = due
        self._write(data)
        return due

    def refresh_stop(
        self,
        light: str,
        index: int,
        tile: Tile,
        objects: Sequence[Dict[str, Any]],
        now: datetime,
    ) -> Dict[str, Any]:
        """Replace one stop of ``light``'s reference with a new frame nobody hides anything in: its pose is
        refined against the stored neighbors, the places are merged again and the picture redrawn."""
        with self._lock:
            data = json.loads(json.dumps(self._data))
        model = CameraModel.from_dict(data["camera"])
        reference = data["references"][light]
        records = reference["stops"]
        stored = [_stop_result(record, self.stop_jpeg(record)) for record in records]
        frames = [Frame(*stop.tile.head(), stop.tile.approach, decode(stop.tile.jpeg), nudge=stop.nudge) for stop in stored]
        frames[index] = Frame(*tile.head(), tile.approach, decode(tile.jpeg))
        refined = refine_poses(frames, model, free=[index])
        things, persons = split_boxes(objects)
        frame = frames[index]
        assert frame.pose is not None
        stored[index] = StopResult(tile, frame.pose, frame.nudge, things, persons)
        write_atomic(self.folder / records[index]["file"], tile.jpeg)
        records[index] = _stop_record(index, stored[index], records[index]["file"])
        reference["rechecks"] = [entry for entry in reference.get("rechecks", []) if entry["stop"] != index]
        places = places_of(model, stored)
        if data["places_light"] == light:
            data["places"] = places
            data["places_captured"] = now.isoformat(timespec="minutes")
        picture = panorama_picture(model, stored, places)
        write_atomic(self.folder / f"panorama_{REFERENCES[light]}.jpg", picture)
        if reference.get("coverage") == "full":
            write_atomic(self.folder / f"panorama_{REFERENCES[light]}_full.jpg", picture)
        self._write(data)
        return {"stop": index, "pairs": refined["pairs"], "places": len(places)}

    # --- changes ---------------------------------------------------------------------------------

    def change_at(self, stop: Dict[str, Any], frame: Any) -> Dict[str, Any]:
        """How much the stop changed since its reference, overall and for each place in view (0..1)."""
        mask = edge_change(self.stop_jpeg(stop), frame)
        height, width = mask.shape
        result: Dict[str, Any] = {"pan": stop["pan"], "tilt": stop["tilt"], "change": round(float(mask.mean()), 3), "places": {}}
        model = self.model()
        for place in self.places():
            box = self._box_in_stop(model, place, stop, width, height)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            region = mask[y0:y1, x0:x1]
            if region.size:
                result["places"][place["name"]] = round(float(region.mean()), 3)
        return result

    @staticmethod
    def _box_in_stop(
        model: CameraModel, place: Dict[str, Any], stop: Dict[str, Any], width: int, height: int
    ) -> Optional[Tuple[int, int, int, int]]:
        """The place's box in the stop frame's pixels (None when it is not wholly in front of the camera
        or falls outside the frame)."""
        _, np = _vision()
        corners = [(yaw, pitch) for yaw in place["yaw_range"] for pitch in place["pitch_range"]]
        world = np.array([direction_vector(yaw, pitch) for yaw, pitch in corners])
        cam = world @ Pose(stop["yaw"], stop["pitch"]).rotation()
        reference_width, reference_height = STILL_SIZE
        pixels = model.project(cam, reference_width, reference_height)
        if np.isnan(pixels).any():
            return None
        xs = np.clip(pixels[:, 0] / reference_width, 0.0, 1.0)
        ys = np.clip(pixels[:, 1] / reference_height, 0.0, 1.0)
        x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
        if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
            return None
        return int(x0 * width), int(y0 * height), int(math.ceil(x1 * width)), int(math.ceil(y1 * height))


def direction_vector(yaw: float, pitch: float) -> Tuple[float, float, float]:
    """The world unit vector of a direction (degrees): yaw left-positive, pitch up."""
    y, p = math.radians(yaw), math.radians(pitch)
    return (-math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p))
