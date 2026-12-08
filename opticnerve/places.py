"""Other places, for the owner: what the cameras of another place see now, and turning one of them.

AGENTS.md rule 5: what is said or seen in one place stays there; through its bodies only the recognized
owner reaches another place. The conversation tool (realtime/tools.py look_at_place) lets the owner do it,
recognized when the conversation began and with nobody in view the pet does not know; this module only
reaches the cameras:

  reachable  a camera the owner switched off for this ("reachable": false in its profile, or
             OPTICNERVE_REACHABLE=false for every camera) is never reached from another place
  images     a 'live' marks each of its cameras while images are off there (someone there asked):
             vision_off_file. Such a camera shows no picture to another place either. The mark goes when
             images come back on or that 'live' ends; after a crash it stays until that camera's next
             'live' starts, so the camera shows nothing meanwhile
  head       turning a camera of another place takes its body lock: a head its own 'live' (or another
             controller) holds is not turned from elsewhere, and the picture is taken as it points

The cameras are reached directly (RTSP, ONVIF), not through a 'live' of that place: none may run there.
"""

from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import paths
from .body import BODY_LOCK_FILE
from .config import Config, camera_place, camera_room, capability_on, load_camera_profiles, profile_text
from .errors import ConfigError
from .files import exclusive_lock
from .hub import mosaic_jpeg
from .media import base_ffmpeg_command_for_source, parse_media_source
from .proc import missing_executable_error
from .ptz import validate_position
from .security import mask_secret

VISION_OFF_FILE = "vision-off"
TURN_SPEED = 0.5
SNAPSHOT_WORKERS = 4
GRAB_TIMEOUT_SECONDS = 20
# A camera of another place reached from here, before it is loaded: (profile, room).
Reachable = Tuple[str, str]
# One JPEG of what a camera sees now.
Grab = Callable[[Config], bytes]
# Turns a camera's head to (pan, tilt) and returns where it settled.
Turn = Callable[[Config, float, float], Tuple[float, float]]


# --- images off at a camera, as its 'live' says ------------------------------------------------


def vision_off_file(camera: str) -> Any:
    return paths.camera_runtime_file(VISION_OFF_FILE, camera)


def mark_vision(camera: str, mode: str) -> None:
    """What a 'live' of ``camera`` tells the other places: images are off there ("off") or not."""
    path = vision_off_file(camera)
    if mode == "off":
        path.touch()
    else:
        path.unlink(missing_ok=True)


def images_off(camera: str) -> bool:
    return vision_off_file(camera).exists()


# --- the cameras of other places ---------------------------------------------------------------


def other_places(place: str) -> Dict[str, Tuple[Reachable, ...]]:
    """The cameras of every place but ``place`` that may be reached from elsewhere, by place, read from the
    profiles without loading them (no secret of another place is read before the owner asks for it). A Pocket 3
    films wherever it goes: it is no camera of a place."""
    found: Dict[str, List[Reachable]] = {}
    for name, profile in (("", {}), *load_camera_profiles().items()):
        where = camera_place(name, profile)
        if where == place or (not name and not os.getenv("OPTICNERVE_HOST", "").strip()):
            continue
        if profile_text(profile, "model", "OPTICNERVE_CAMERA_MODEL", "C210").upper() == "POCKET3":
            continue
        if capability_on("OPTICNERVE_REACHABLE", "reachable", name, profile):
            found.setdefault(where, []).append((name, camera_room(name, profile, where)))
    return {where: tuple(cameras) for where, cameras in sorted(found.items())}


def grab_jpeg(config: Config) -> bytes:
    """One JPEG from the camera's own small stream (whatever OPTICNERVE_VIDEO_SOURCE says), kept in memory: no
    picture of another place is ever written here."""
    command = base_ffmpeg_command_for_source(config, parse_media_source("camera", "video"), config.sensor_stream) + [
        "-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "2", "pipe:1",
    ]  # fmt: skip
    try:
        result = subprocess.run(command, capture_output=True, timeout=GRAB_TIMEOUT_SECONDS)
    except FileNotFoundError as exc:
        raise missing_executable_error("ffmpeg") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"The camera of the {config.room} sent no picture within {GRAB_TIMEOUT_SECONDS}s") from exc
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-300:] or f"ffmpeg exit code {result.returncode}"
        raise RuntimeError(mask_secret(f"No picture from the camera of the {config.room}: {detail}", config.secret_values()))
    return result.stdout


def turn_head(config: Config, pan: float, tilt: float) -> Tuple[float, float]:
    """Turn a camera's head with ONVIF; its failures (a timeout, a fault) become RuntimeError."""
    from .ptz import create_ptz, require_onvif

    require_onvif()
    from onvif.exceptions import ONVIFError
    from zeep.exceptions import Error as ZeepError

    try:
        with create_ptz(config) as session:
            return session.look_at(pan, tilt, TURN_SPEED)
    except (ONVIFError, ZeepError) as exc:
        raise RuntimeError(mask_secret(f"The head did not turn: {exc}", config.secret_values())) from exc


class _HeadBusy(Exception):
    pass


@dataclass(frozen=True)
class _Tile:
    label: str
    frame: Any
    report: Dict[str, Any]


class Elsewhere:
    """What a conversation of ``place`` may see of the other places, for the owner (the caller checks who
    asks): ``places`` names them with the rooms of their cameras, look() takes the pictures."""

    def __init__(self, place: str, *, grab: Grab = grab_jpeg, turn: Turn = turn_head):
        self.place = place
        self._cameras = other_places(place)
        self._grab = grab
        self._turn = turn

    @property
    def places(self) -> Dict[str, Tuple[str, ...]]:
        return {where: tuple(room for _, room in cameras) for where, cameras in self._cameras.items()}

    def look(
        self,
        place: str,
        room: Optional[str] = None,
        turn: Optional[Tuple[float, float]] = None,
        dry_run: bool = False,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """(one picture with a tile per camera, named by its room and the time there; what each camera did).
        ``room`` picks one camera; ``turn`` (pan, tilt) turns it first, which needs it when the place has
        several. ``dry_run`` only says where the head would turn."""
        if place == self.place:
            raise ConfigError(f"{place} is the place you are in: look, or look_everywhere for its other cameras")
        if place not in self._cameras:
            known = ", ".join(self._cameras) or "none"
            raise ConfigError(f"Unknown place: {place}. The places you can look at from here: {known}")
        cameras = self._load(place, room)
        if turn is not None:
            validate_position(*turn)
            if len(cameras) > 1:
                rooms = ", ".join(camera.room for camera in cameras)
                raise ConfigError(f"{place} has several cameras ({rooms}): say which room's camera to turn")
        with ThreadPoolExecutor(max_workers=min(SNAPSHOT_WORKERS, len(cameras)), thread_name_prefix="tapo-place-look") as pool:
            tiles = list(pool.map(lambda camera: self._view(camera, turn, dry_run), cameras))
        # Images may have been turned off at a camera while another one was still taking its picture.
        tiles = [
            _off(camera) if tile.frame is not None and images_off(camera.camera_profile) else tile
            for camera, tile in zip(cameras, tiles)
        ]
        if not any(tile.frame is not None for tile in tiles):
            failures = [tile.report["note"] for tile in tiles if tile.report.get("error")]
            if failures:
                raise RuntimeError(f"No camera of {place} answered: {failures[0]}")
        picture = mosaic_jpeg([(tile.label, tile.frame) for tile in tiles])
        return picture, {"place": place, "cameras": [tile.report for tile in tiles]}

    def _load(self, place: str, room: Optional[str]) -> List[Config]:
        """The cameras of ``place`` (only that room's with ``room``), loaded as they are now."""
        pairs = list(self._cameras[place])
        if room is not None:
            wanted = " ".join(room.split()).casefold()
            pairs = [pair for pair in pairs if pair[1].casefold() == wanted]
            if not pairs:
                rooms = ", ".join(name for _, name in self._cameras[place])
                raise ConfigError(f"{place} has no camera in the room {room!r}; its rooms: {rooms}")
        cameras = []
        for name, known_room in pairs:
            camera = Config.load(name)
            if (camera.camera_profile, camera.place, camera.room) != (name, place, known_room) or not camera.reachable:
                raise ConfigError(f"The camera profile {name!r} of {paths.cameras_file()} changed since this 'live' started")
            cameras.append(camera)
        return cameras

    def _view(self, camera: Config, turn: Optional[Tuple[float, float]], dry_run: bool) -> _Tile:
        report = _report(camera)
        if images_off(camera.camera_profile):
            return _off(camera)
        if turn is not None:
            try:
                report["turned"] = self._turned(camera, turn, dry_run)
            except (RuntimeError, OSError) as exc:
                why = mask_secret(str(exc), camera.secret_values())[:300] or type(exc).__name__
                report["turned"] = {"to": [round(value, 3) for value in turn], "done": False, "why": why}
        try:
            frame = self._frame(camera)
        except (RuntimeError, OSError) as exc:
            note = mask_secret(str(exc), camera.secret_values())[:300] or type(exc).__name__
            report.update(picture=False, error=True, note=note)
            return _Tile(f"{camera.room} (no picture)", None, report)
        report["picture"] = True
        return _Tile(f"{camera.room}, {report['time_there']} there", frame, report)

    def _turned(self, camera: Config, turn: Tuple[float, float], dry_run: bool) -> Dict[str, Any]:
        to = [round(value, 3) for value in turn]
        if dry_run:
            return {"to": to, "simulated": True}
        lock = paths.camera_runtime_file(BODY_LOCK_FILE, camera.camera_profile)
        try:
            with exclusive_lock(lock, 0.0, _HeadBusy):
                pan, tilt = self._turn(camera, *turn)
        except _HeadBusy:
            return {"to": to, "done": False, "why": "its own pet is using that head now; the picture is as it points"}
        return {"to": to, "done": True, "position": [round(pan, 3), round(tilt, 3)]}

    def _frame(self, camera: Config) -> Any:
        from .pet.senses import require_vision

        cv2, np = require_vision()
        frame = cv2.imdecode(np.frombuffer(self._grab(camera), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"The picture of the camera of the {camera.room} could not be read")
        return frame


def _report(camera: Config) -> Dict[str, Any]:
    return {"room": camera.room, "time_there": camera.now().strftime("%H:%M")}


def _off(camera: Config) -> _Tile:
    report = {**_report(camera), "picture": False, "note": "someone there turned images off"}
    return _Tile(f"{camera.room} (images off there)", None, report)


def places_text(places: Dict[str, Sequence[str]]) -> str:
    """The other places for the instructions: "oficina (rooms: oficina); shield (rooms: shield)"."""
    return "; ".join(f"{where} (rooms: {', '.join(rooms)})" for where, rooms in places.items())
