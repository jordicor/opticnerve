"""Looking for someone to talk to: local face checks at each stop, the brain only when no face shows.

Used by the inner mind before it opens a conversation (its moves go through the pet engine)
and, inside a conversation, by the realtime tool find_person (with the body handed over).

If a face is in view already, the head just centers it. Otherwise it stops at SEEK_PANS
(level): first at the stop nearest to where a face was last seen (within LAST_SEEN_SECONDS),
then from the nearer end to the other. At each stop the vision sense's face checks of frames
that show the head standing there (pictures.STREAM_LAG_SECONDS after it stopped) answer; the
first stop with a face ends the sweep and the head turns to center that face (faces.py:
face_direction). Only when no stop showed a face (a back turned, someone far away) do the
stop pictures go to the brain, if there is one, in one call that only answers which picture
shows a person. Nothing is described, stored or written to the map or the diary.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..ai_json import parse_ai_json
from ..pet.faces import Face, FaceWatch, Sighting, face_direction
from ..pet.pictures import STREAM_LAG_SECONDS, jpeg
from ..ptz import position_degrees
from .camera_model import CameraModel

# Five stops 0.4 apart (about 68 degrees) cover the whole turn with the lens' wide view.
SEEK_PANS = (-0.8, -0.4, 0.0, 0.4, 0.8)
SEEK_TILT = 0.0
# Full speed: someone is waiting to talk (never during quiet hours, when the pet does not talk).
SEEK_SPEED = 1.0
# Face checks of a still view are read for this long at each stop (the sense checks every 0.4 s).
FACE_WINDOW_SECONDS = 0.9
# A face seen in view this recently counts as "in view now".
IN_VIEW_SECONDS = 1.5
# Where a face was last seen guides the first stop for this long.
LAST_SEEN_SECONDS = 600.0
SEEK_INSTRUCTIONS = (
    "You are the eyes of a small pet that lives in a home camera. Someone may want to talk with it, and it is "
    "looking for them. You get several pictures taken while its head turned around the room, numbered from 0 in "
    "the order given. Answer ONLY with a JSON object, no text around it: "
    '{"person": the number of the picture where a person is clearly visible (the most visible one if several), '
    "or null if there is nobody}. "
    "Do not describe anyone: the number is all the pet needs."
)


class SeekError(ValueError):
    """The brain's answer to the seek question is not usable."""


@dataclass(frozen=True)
class Found:
    """Where to turn to face someone: by a face (centered) or by the brain (a stop), and their picture."""

    pan: float
    tilt: float
    picture: bytes
    how: str
    # By a face: where the head pointed in the frame that showed it, and where the face was in that frame (0..1)
    # with its detector score; kept for the log, so a turn toward the wrong spot can be told apart later.
    seen_from: Optional[Tuple[float, float]] = None
    face_at: Optional[Tuple[float, float]] = None
    score: Optional[float] = None

    def describe(self) -> str:
        if self.how != "face" or self.seen_from is None or self.face_at is None or self.score is None:
            return f"by the {self.how}"
        return (
            f"by a face at ({self.face_at[0]:.2f}, {self.face_at[1]:.2f}) of the frame seen from pan "
            f"{self.seen_from[0]:.3f}, tilt {self.seen_from[1]:.3f}, score {self.score:.2f}"
        )


def sweep_order(pan: float, last_seen: Optional[float] = None) -> Tuple[float, ...]:
    """The stops: nearest to ``last_seen`` first (when given), then from the end nearest to the head to the other."""
    first: Tuple[float, ...] = ()
    if last_seen is not None:
        first = (min(SEEK_PANS, key=lambda stop: abs(stop - last_seen)),)
        pan = first[0]
    ordered = SEEK_PANS if abs(pan - SEEK_PANS[0]) <= abs(pan - SEEK_PANS[-1]) else tuple(reversed(SEEK_PANS))
    return first + tuple(stop for stop in ordered if stop not in first)


def seek_prompt(stops: Sequence[float]) -> str:
    pictures: List[Dict[str, Any]] = []
    for index, pan in enumerate(stops):
        degrees, _ = position_degrees(pan, SEEK_TILT)
        pictures.append({"picture": index, "pan": pan, "degrees_from_center": degrees})
    return json.dumps({"pictures": pictures})


def parse_seek(raw: str, count: int) -> Optional[int]:
    """The picture number with a person, or None for nobody."""
    try:
        data = parse_ai_json(raw)
    except ValueError as exc:
        raise SeekError(str(exc)) from exc
    if not isinstance(data, dict) or "person" not in data:
        raise SeekError('the answer has no "person" field')
    person = data["person"]
    if person is None:
        return None
    if isinstance(person, bool) or not isinstance(person, int) or not 0 <= person < count:
        raise SeekError(f'"person" must be a picture number from 0 to {count - 1} or null; got {person!r}')
    return person


def ask_brain(brain: Any, stops: Sequence[float], frames: Sequence[bytes]) -> Optional[int]:
    """Which of the frames (one per stop) shows a person, or None."""
    images = [base64.b64encode(frame).decode("ascii") for frame in frames]
    return parse_seek(brain.think(SEEK_INSTRUCTIONS, seek_prompt(stops), images), len(frames))


class Sweep:
    """The face checks of one search: call check(pan) each time the head stopped at a stop.

    ``snapshot`` gives the JPEG kept for each stop (default: the stream's newest frame)."""

    def __init__(
        self,
        body: Any,
        watch: FaceWatch,
        *,
        model: CameraModel,
        snapshot: Optional[Callable[[], bytes]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._body = body
        self._watch = watch
        self._model = model
        self._snapshot = snapshot or (lambda: jpeg(body.frames().latest()[1]))
        self._clock = clock
        self.stops: List[float] = []
        self.pictures: List[bytes] = []
        self.found: Optional[Found] = None

    def in_view(self) -> Optional[Found]:
        """A face the pet sees right now, if any (no move needed to find it)."""
        sighting = self._watch.latest(IN_VIEW_SECONDS)
        if sighting is None or not sighting.faces or sighting.head is None or self._body.moving():
            return None
        return self._found(sighting, sighting.head)

    def check(self, pan: float) -> bool:
        """After the head stopped at ``pan``: True once a face shows there (the sweep can end)."""
        stopped = self._clock()
        ready = stopped + STREAM_LAG_SECONDS
        end = ready + FACE_WINDOW_SECONDS
        after = ready
        while True:
            sighting = self._watch.wait_newer(after, max(0.0, end - self._clock()) + STREAM_LAG_SECONDS)
            if sighting is None:
                raise RuntimeError("No face check from the vision sense while looking for someone")
            # A face counts once the picture is still: in a moving one (head None) its direction would be wrong.
            if sighting.faces and sighting.head is not None:
                self.found = self._found(sighting, sighting.head)
                return True
            if sighting.at >= end:
                break
            after = sighting.at
        self.stops.append(pan)
        self.pictures.append(self._snapshot())
        return False

    def _found(self, sighting: Sighting, head: Tuple[float, float]) -> Found:
        face: Optional[Face] = sighting.best()
        assert face is not None
        pan, tilt = face_direction(self._model, head, face)
        return Found(
            pan=pan,
            tilt=tilt,
            picture=self._snapshot(),
            how="face",
            seen_from=(head[0], head[1]),
            face_at=face.center,
            score=face.score,
        )


def look_around(
    body: Any,
    watch: FaceWatch,
    model: CameraModel,
    brain: Any = None,
    snapshot: Optional[Callable[[], bytes]] = None,
    *,
    check_vision: Callable[[], None] = lambda: None,
) -> Optional[Found]:
    """Search with a body this caller holds (a conversation) and face the person; None if nobody shows."""
    check_vision()
    sweep = Sweep(body, watch, model=model, snapshot=snapshot)
    found = sweep.in_view()
    if found is None:
        last = watch.last_seen()
        recent = last is not None and last.head is not None and watch.age(last) <= LAST_SEEN_SECONDS
        for pan in sweep_order(body.position()[0], last.head[0] if recent else None):  # type: ignore[union-attr]
            check_vision()
            body.look_at(pan, SEEK_TILT, SEEK_SPEED)
            check_vision()
            if sweep.check(pan):
                found = sweep.found
                break
    if found is None and brain is not None and sweep.pictures:
        check_vision()
        index = ask_brain(brain, sweep.stops, sweep.pictures)
        if index is not None:
            found = Found(pan=sweep.stops[index], tilt=SEEK_TILT, picture=sweep.pictures[index], how="brain")
    if found is not None:
        check_vision()
        body.look_at(found.pan, found.tilt, SEEK_SPEED)
    return found
