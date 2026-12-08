"""Faces in a frame, where the pet last saw one, and who the people who enrolled are.

FaceDetector runs OpenCV's FaceDetectorYN with the pinned YuNet model (MIT): boxes, five
landmarks and a score per face, a few milliseconds per 640x360 frame on a laptop CPU. The
landmarks tell whether a face looks at the camera (the nose sits between the eyes). Alone it
knows "someone looks at me, a bit to the left", never who.

PeopleRecognizer says who is in view among the people enrolled at a place (people.py), when a
conversation opens: ArcFace (InsightFace's buffalo_l recognizer, non-commercial research license) turns
each face, aligned on YuNet's five landmarks, into 512 numbers, and the cosine similarity to their
templates says who it is (clearly, maybe, or nobody). That embedding is never stored or sent: a face that
matches nobody is dropped right there. The rules come from Biography Reimagined's work with the same
model on the owner's photo archive: a person is clear only with a margin over the next one (a parent and
a child), the same face seen twice in a frame (a mirror, a screen) counts once, one person is in a frame
once, and the last frames of the main stream vote.

FaceWatch keeps the latest check of the vision sense (with where the head pointed) so a
search, a conversation or the inner mind can ask "is anyone in view now?" without a camera
request of their own. face_direction turns a face's place in the frame into the absolute
head position that centers it, through the camera's measured lens and head (mind/camera_model.py).
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ..ptz import clamp_position
from .pictures import STREAM_LAG_SECONDS

if TYPE_CHECKING:
    from ..config import Config
    from ..mind.camera_model import CameraModel
    from ..people import Person

# Biography's comparison on 482 photos: OpenCV's default 0.9 misses one face in four of 60 px
# or more that InsightFace finds; at 0.5 YuNet finds the same faces.
FACE_SCORE = 0.5
FACE_NMS = 0.3
FACE_TOP_K = 50
# Nose offset from the eye midpoint, in eye distances: up to this the face looks at the camera
# (about 25 degrees of head turn either way).
FRONTAL_YAW_RATIO = 0.3
# Where a face is, as a head position, comes from the camera's measured model (mind/camera_model.py): its lens
# and how its head turns (a C210's +pan looks left, a C200's right). Any 16:9 size: the model scales with it.
FRAME_SIZE = (1920, 1080)
# ArcFace's cosine similarity of a face to a person's nearest template: clear from MATCH_CLEAR when it also
# beats the next person by MATCH_MARGIN, maybe from MATCH_DOUBT. Biography Reimagined's calibration of this
# model on the owner's photo archive (2026-11-19); not yet measured on camera frames.
MATCH_CLEAR = 0.35
MATCH_DOUBT = 0.30
MATCH_MARGIN = 0.10
# Two faces of one frame at least this alike are one face seen twice (a mirror, a screen, a photo in the room):
# on that archive two different people of one photo never passed 0.467 (24,256 pairs).
COPY_SIMILARITY = 0.50
# People are recognized on the keyframes of the camera's main stream (one every 2 s on a Tapo, for almost no
# work) at this size, where a face across a living room is twice as wide as in the pet's 640x360 picture; the
# frames of the last RECOGNITION_SECONDS vote: a person counts when clear in the latest and in most of them,
# at least two. The first keyframe takes about 8 s; a stream that sends none for longer has failed. A scan or a
# recheck borrows that stream for its full-resolution stills (KeyframeFeed).
RECOGNITION_SIZE = (1280, 720)
RECOGNITION_FRAMES = 3
# Someone enrolled is known only when clear in at least this many frames: one look is not enough.
KNOWN_LOOKS = 2
RECOGNITION_SECONDS = 5.0
RECOGNITION_FIRST_FRAME_SECONDS = 30.0
RECOGNITION_STALL_SECONDS = 15.0
# A face is compared with the enrolled people only when it can be told: wide enough (pixels of a
# RECOGNITION_SIZE frame; smaller faces never made a group of their own on the owner's archive), a sure
# detection (a still object in a room scored about 0.72 in every frame while a real face scored 0.92;
# measured 2026-11-21 on the Miami C210) and not turned too far away (nose offset in eye distances).
MIN_IDENTIFY_FACE_PIXELS = 60
MIN_IDENTIFY_SCORE = 0.8
MAX_IDENTIFY_YAW_RATIO = 0.5
# ArcFace's aligned face: where the five landmarks go in its 112x112 picture (InsightFace's arcface_dst).
ALIGNED_SIZE = 112
ARCFACE_POINTS = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041))


@dataclass(frozen=True)
class Face:
    """One face, relative to the frame: x, y, width and height from 0 to 1."""

    x: float
    y: float
    width: float
    height: float
    score: float
    yaw_ratio: float

    @property
    def center(self) -> Tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    @property
    def frontal(self) -> bool:
        return abs(self.yaw_ratio) <= FRONTAL_YAW_RATIO

    @property
    def side(self) -> str:
        center = self.center[0]
        return "left" if center < 1.0 / 3.0 else "right" if center > 2.0 / 3.0 else "center"

    def as_dict(self) -> Dict[str, Any]:
        cx, cy = self.center
        return {
            "center": [round(cx, 3), round(cy, 3)],
            "width": round(self.width, 3),
            "score": round(self.score, 2),
            "frontal": self.frontal,
            "yaw_ratio": round(self.yaw_ratio, 2),
        }


def yaw_ratio(landmarks: Sequence[float]) -> float:
    """How far the nose sits from the midpoint of the eyes, in eye distances (0 = facing the camera).

    YuNet's landmarks: right eye, left eye, nose tip, right and left mouth corners, as x, y pairs."""
    right_x, right_y, left_x, left_y, nose_x = (float(value) for value in landmarks[:5])
    eye_distance = math.hypot(left_x - right_x, left_y - right_y)
    if eye_distance <= 0.0:
        return math.inf
    return (nose_x - (right_x + left_x) / 2.0) / eye_distance


@dataclass(frozen=True)
class Match:
    """Who a face is: ``person`` when it is clearly them, ``maybe`` when it is probably them (the doubt band, or
    clear but hardly more than someone else), neither for nobody enrolled here; ``score`` the best similarity,
    ``feature`` the face's embedding (only for comparing faces of the same frame, never kept)."""

    person: Optional[str]
    maybe: Optional[str]
    score: float
    feature: Any = field(default=None, compare=False, repr=False)


def faces_from_rows(rows: Any, frame_width: int, frame_height: int) -> List[Face]:
    """FaceDetectorYN rows (x, y, w, h, ten landmark coordinates, score) as relative faces, biggest first."""
    faces: List[Face] = []
    for row in [] if rows is None else rows:
        x, y, width, height = (float(value) for value in row[:4])
        faces.append(
            Face(
                x=max(0.0, x) / frame_width,
                y=max(0.0, y) / frame_height,
                width=width / frame_width,
                height=height / frame_height,
                score=float(row[14]),
                yaw_ratio=yaw_ratio(row[4:14]),
            )
        )
    return sorted(faces, key=lambda face: face.width * face.height, reverse=True)


class FaceEmbedder:
    """ArcFace (buffalo_l's w600k_r50, run by OpenCV's DNN): a face, aligned on its five YuNet landmarks, as a unit
    vector of 512 numbers (two of the same person point the same way). About 60 ms per face on a laptop CPU."""

    def __init__(self, model_path: Any):
        from .senses import require_vision

        self._cv2, self._np = require_vision()
        self._net = self._cv2.dnn.readNetFromONNX(str(model_path))
        self._points = self._np.asarray(ARCFACE_POINTS, dtype=self._np.float32)
        self._lock = threading.Lock()

    def aligned(self, image: Any, row: Any) -> Any:
        """The 112x112 face ArcFace sees; ``row``: the face's YuNet row in ``image`` pixels."""
        cv2, np = self._cv2, self._np
        landmarks = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
        matrix, _ = cv2.estimateAffinePartial2D(landmarks, self._points, method=cv2.LMEDS)
        if matrix is None:
            raise RuntimeError("The face's landmarks could not be aligned")
        return cv2.warpAffine(image, matrix, (ALIGNED_SIZE, ALIGNED_SIZE), borderValue=0.0)

    def embed(self, aligned: Any) -> Any:
        cv2, np = self._cv2, self._np
        blob = cv2.dnn.blobFromImage(aligned, 1.0 / 127.5, (ALIGNED_SIZE, ALIGNED_SIZE), (127.5, 127.5, 127.5), swapRB=True)
        with self._lock:
            self._net.setInput(blob)
            feature = self._net.forward()[0].astype(np.float64)
        norm = float(np.linalg.norm(feature))
        if not norm > 0.0:
            raise RuntimeError("ArcFace gave an empty embedding")
        return feature / norm

    def __call__(self, image: Any, row: Any) -> Any:
        return self.embed(self.aligned(image, row))


def face_quality(aligned: Any) -> Tuple[float, float]:
    """(sharpness, brightness) of an aligned face: the variance of its Laplacian and its mean gray level from 0 to
    1, on the 112x112 picture the recognizer sees, so faces of any size compare (Biography's face-quality/v1)."""
    from .senses import require_vision

    cv2, np = require_vision()
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean()) / 255.0


class FaceIdentifier:
    """Who a face is among the people at home at this place (people.people_at); nothing about anyone
    else is kept: their embedding only lives in this call. A face that two people could be is at most a
    maybe of the nearer one (nobody gets someone else's role)."""

    def __init__(self, embed: Callable[[Any, Any], Any], people: Sequence["Person"]):
        import numpy as np

        if not people:
            raise ValueError("a FaceIdentifier needs someone to recognize")
        self._embed = embed
        self._templates = []
        for person in people:
            templates = np.asarray(person.templates, dtype=np.float64)
            self._templates.append((person.id, templates / np.linalg.norm(templates, axis=1, keepdims=True)))

    def __call__(self, image: Any, row: Any) -> Match:
        return self.match(self._embed(image, row))

    def match(self, feature: Any) -> Match:
        scores = sorted(
            ((float((templates @ feature).max()), person_id) for person_id, templates in self._templates), reverse=True
        )
        best, best_id = scores[0]
        second = scores[1][0] if len(scores) > 1 else -1.0
        if best >= MATCH_CLEAR and best - second >= MATCH_MARGIN:
            return Match(best_id, None, best, feature)
        return Match(None, best_id if best >= MATCH_DOUBT else None, best, feature)


def sure_face(row: Any) -> bool:
    """A YuNet detection sure enough to count as a face for people (enrollment, who is in view)."""
    return float(row[14]) >= MIN_IDENTIFY_SCORE


def identifiable(row: Any) -> bool:
    """A face that can be compared with the enrolled people: sure, wide enough and not turned too far."""
    return sure_face(row) and float(row[2]) >= MIN_IDENTIFY_FACE_PIXELS and abs(yaw_ratio(row[4:14])) <= MAX_IDENTIFY_YAW_RATIO


@dataclass(frozen=True)
class Presence:
    """Who is in view: the enrolled people recognized, how many faces count as guests (``others``: strangers,
    and faces the pet is not sure of: a guest for permissions, AGENTS.md rule 5), how many sure faces could not
    be told (``unclear``: too small, turned away, a second face like someone already in view: maybe anyone, so
    nothing personal is told while they are there); ``maybe``: the enrolled people some guests may be (never said
    to the model: a stranger would learn who lives here). Detections that are not sure faces count for nothing.
    ``seen`` is False when there was no picture at all: one guest, as the pet cannot tell who is there."""

    known: Tuple["Person", ...]
    others: int
    unclear: int = 0
    maybe: Tuple["Person", ...] = ()
    seen: bool = True

    @property
    def only_guests(self) -> bool:
        return not self.known and self.others > 0


def settled_frames(frames: Sequence[Tuple[float, Any]], still: float, now: float) -> List[Tuple[float, Any]]:
    """The (monotonic time, frame) pairs taken since the head settled ``still`` seconds before ``now``; none
    while fewer than KNOWN_LOOKS. A turning head blurs every face and the stream shows it STREAM_LAG_SECONDS
    late, so a face of before the turn is not in view now; and one look would make someone enrolled a guest."""
    if still < STREAM_LAG_SECONDS:
        return []
    since = [(at, frame) for at, frame in frames if at >= now - still + STREAM_LAG_SECONDS]
    return since if len(since) >= KNOWN_LOOKS else []


class PeopleRecognizer:
    """Who is in view among the people enrolled at ``place``, read from disk at every call, so a person deleted
    is no longer recognized. Run when a conversation opens (on the last frames of the main stream), not on every
    face check."""

    def __init__(self, detector: "FaceDetector", embed: Callable[[Any, Any], Any], place: str):
        self._detector = detector
        self._embed = embed
        self._place = place

    def __call__(self, frames: Sequence[Any]) -> Optional[Presence]:
        """None when nobody is enrolled at this place (nothing to tell). ``frames``: the latest last. The frames
        vote: someone enrolled is known when clear in the latest one and in most of them, at least two (one look
        is not enough to hand anyone their memories); anyone seen in one of them is still there (the most guests
        and unclear faces of any one frame count), and a face of someone enrolled who is not known is a guest.
        No frame at all (the first seconds, or the stream lent to a scan) is a guest the pet did not see: it
        cannot tell anyone in view, nor whether a stranger is there."""
        from ..people import people_at

        people = people_at(self._place)
        if not people:
            return None
        if not frames:
            return Presence((), 1, seen=False)
        by_id = {person.id: person for person in people}
        identify = FaceIdentifier(self._embed, people)
        frames_seen = [self._frame(identify, frame) for frame in frames]
        clear = Counter(person for seen in frames_seen for kind, person in seen if kind == "known")
        latest = {person for kind, person in frames_seen[-1] if kind == "known"}
        known = {person for person in latest if clear[person] >= KNOWN_LOOKS and 2 * clear[person] > len(frames_seen)}
        others = max(
            sum(1 for kind, person in seen if kind == "other" or (person is not None and person not in known))
            for seen in frames_seen
        )
        unclear = max(sum(1 for kind, _ in seen if kind == "unclear") for seen in frames_seen)
        maybe = {person for seen in frames_seen for _, person in seen if person is not None} - known
        return Presence(
            tuple(by_id[person] for person in sorted(known)), others, unclear, tuple(by_id[person] for person in sorted(maybe))
        )

    def _frame(self, identify: FaceIdentifier, frame: Any) -> List[Tuple[str, Optional[str]]]:
        """What each face of one frame is: ("known", id), ("maybe", id), ("other", None) or ("unclear", None)."""
        image = self._detector.bgr(frame)
        rows = self._detector.rows(image)
        seen: List[Tuple[str, Optional[str]]] = []
        matches: List[Match] = []
        for row in [] if rows is None else rows:
            if not sure_face(row):
                continue
            if not identifiable(row):
                seen.append(("unclear", None))
                continue
            matches.append(identify(image, row))
        # The same face seen twice (a mirror, a screen, a photo in the room) counts once, as its best view: two
        # faces this alike that the pet takes for the same one (or the same nobody). Two it takes for different
        # people both stay: a companion is never hidden behind someone recognized.
        matches.sort(key=lambda match: match.score, reverse=True)
        faces: List[Match] = []
        for match in matches:
            who = match.person or match.maybe
            if all(float(match.feature @ face.feature) < COPY_SIMILARITY or (face.person or face.maybe) != who for face in faces):
                faces.append(match)
        # One person is in a frame once: a second face like someone already in it is someone else, or a picture.
        taken: set = set()
        for match in faces:
            person = match.person or match.maybe
            if person is not None and person in taken:
                seen.append(("unclear", None))
            elif match.person is not None:
                taken.add(person)
                seen.append(("known", person))
            elif match.maybe is not None:
                taken.add(person)
                seen.append(("maybe", person))
            else:
                seen.append(("other", None))
        return seen


class FaceDetector:
    """YuNet on BGR frames of any size; thread-safe, one detection at a time."""

    def __init__(self, model_path: Any, score: float = FACE_SCORE):
        from .senses import require_vision

        self._cv2, _ = require_vision()
        self._detector = self._cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score, FACE_NMS, FACE_TOP_K)
        self._size: Optional[Tuple[int, int]] = None
        self._lock = threading.Lock()

    def bgr(self, frame: Any) -> Any:
        return frame if frame.ndim == 3 else self._cv2.cvtColor(frame, self._cv2.COLOR_GRAY2BGR)

    def rows(self, image: Any) -> Any:
        """YuNet's raw rows for a BGR image (x, y, w, h, ten landmark coordinates, score), or None."""
        height, width = image.shape[:2]
        with self._lock:
            if self._size != (width, height):
                self._detector.setInputSize((width, height))
                self._size = (width, height)
            _, rows = self._detector.detect(image)
        return rows

    def __call__(self, frame: Any) -> List[Face]:
        image = self.bgr(frame)
        height, width = image.shape[:2]
        return faces_from_rows(self.rows(image), width, height)


def yunet_detector() -> FaceDetector:
    from ..models import model_path

    return FaceDetector(model_path("face-yunet"))


def people_recognizer(config: "Config") -> Optional[PeopleRecognizer]:
    """Who is in view at this camera's place, or None when recognition is off there or nobody is enrolled
    at this place now (people added later count after a restart; deleted ones stop counting at once)."""
    from ..models import model_path
    from ..people import people_at

    if not config.recognize_people or not people_at(config.place):
        return None
    return PeopleRecognizer(yunet_detector(), FaceEmbedder(model_path("face-arcface")), config.place)


class KeyframeFeed:
    """The main stream's keyframes that recognition votes on (a FrameStream from ``open_stream``), which the
    full-resolution still camera of a scan or a recheck borrows: a Tapo serves three streams at a time and refuses
    a fourth ("Operation not permitted", measured 2026-11-22 on the Miami C210), and live already reads its audio
    and its sensor stream. While lent there is no picture to recognize anyone on, as in the first seconds; the
    stream opens again after (its first keyframe takes about 8 s). A stream that could not be closed or opened
    again fails recognition from then on, with its cause."""

    def __init__(self, open_stream: Callable[[], Any], *, clock: Callable[[], float] = time.monotonic):
        self._open = open_stream
        self._clock = clock
        self._lock = threading.Lock()
        self._closed = False
        self._failure: Optional[BaseException] = None
        self._stream: Any = open_stream()
        self._opened_at = clock()

    def _raise_if_failed_locked(self) -> None:
        if self._failure is not None:
            raise RuntimeError(f"The keyframes to recognize people stopped: {self._failure}") from self._failure

    def frames(self) -> List[Tuple[float, Any]]:
        """The keyframes that vote on who is in view, (time, frame) oldest first: none in the first seconds or while
        lent, RuntimeError once the main stream stopped sending them."""
        with self._lock:
            self._raise_if_failed_locked()
            stream, opened_at = self._stream, self._opened_at
            if stream is None:
                return []
            frames = stream.recent(RECOGNITION_SECONDS)
            if frames:
                return frames
            age = stream.stats()["age_seconds"]
        waited = self._clock() - opened_at
        if (age is None and waited > RECOGNITION_FIRST_FRAME_SECONDS) or (age is not None and age > RECOGNITION_STALL_SECONDS):
            raise RuntimeError(
                f"No keyframe to recognize people for {waited if age is None else age:.0f}s from {stream.description}"
            )
        return []

    @contextmanager
    def lent(self) -> Iterator[None]:
        """The stream is closed inside this block and opened again once it ends (not after close())."""
        with self._lock:
            self._raise_if_failed_locked()
            if self._closed or self._stream is None:
                raise RuntimeError("The main stream is closed or already lent")
            stream, self._stream = self._stream, None
        try:
            stream.close()
        except BaseException as exc:  # its place at the camera may still be taken: not opened again
            with self._lock:
                self._failure = exc
            raise
        try:
            yield
        finally:
            # Under the lock, so close() waits for it: nothing opens once the feed closed.
            with self._lock:
                if not self._closed:
                    try:
                        self._stream, self._opened_at = self._open(), self._clock()
                    except BaseException as exc:
                        self._failure = exc
                        raise

    def close(self) -> None:
        with self._lock:
            self._closed = True
            stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()


def face_direction(model: "CameraModel", head: Tuple[float, float], face: Face) -> Tuple[float, float]:
    """The absolute head position (pan, tilt) that puts face in the middle of the frame."""
    return point_direction(model, head, *face.center)


def point_direction(model: "CameraModel", head: Tuple[float, float], cx: float, cy: float) -> Tuple[float, float]:
    """The absolute head position (pan, tilt) that puts the frame point (cx, cy), 0..1, of a frame taken at
    head in the middle: through the camera's lens to a direction, then the head position that faces it."""
    from ..mind.camera_model import Pose, directions

    width, height = FRAME_SIZE
    head_yaw, head_pitch = model.head_angles(*head)
    ray = model.rays([[cx * width, cy * height]], width, height) @ Pose(head_yaw, head_pitch).rotation().T
    yaw, pitch = directions(ray)[0]
    # The turn from where the head is, not the shortest way round: past an end of the travel the head stops
    # at that end instead of swinging all the way to the other.
    turn = (float(yaw) - head_yaw + 180.0) % 360.0 - 180.0
    pan = (head_yaw + turn) / model.pan_deg
    tilt = (float(pitch) - model.tilt_zero) / model.tilt_deg
    return round(clamp_position(pan), 3), round(clamp_position(tilt), 3)


@dataclass(frozen=True)
class Sighting:
    """One face check: when (monotonic), the faces, and where the head pointed (None if unknown)."""

    at: float
    faces: Tuple[Face, ...]
    head: Optional[Tuple[float, float]]

    def best(self) -> Optional[Face]:
        """The face to look at: a frontal one first (someone looking at the pet), then the biggest."""
        if not self.faces:
            return None
        frontal = [face for face in self.faces if face.frontal]
        return (frontal or list(self.faces))[0]


class FaceWatch:
    """The latest face checks of the vision sense, shared with whoever needs them (any thread)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._cond = threading.Condition()
        self._latest: Optional[Sighting] = None
        self._last_seen: Optional[Sighting] = None

    def publish(self, sighting: Sighting) -> None:
        with self._cond:
            self._latest = sighting
            if sighting.faces and sighting.head is not None:
                self._last_seen = sighting
            self._cond.notify_all()

    def latest(self, max_age: float) -> Optional[Sighting]:
        with self._cond:
            sighting = self._latest
        if sighting is None or self._clock() - sighting.at > max_age:
            return None
        return sighting

    def age(self, sighting: Sighting) -> float:
        return self._clock() - sighting.at

    def last_seen(self) -> Optional[Sighting]:
        """The most recent check that found a face with a known head position."""
        with self._cond:
            return self._last_seen

    def wait_newer(self, after: float, timeout: float) -> Optional[Sighting]:
        """The first check of a frame newer than ``after`` (monotonic), or None after ``timeout``."""
        deadline = self._clock() + timeout
        with self._cond:
            while self._latest is None or self._latest.at <= after:
                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    return None
                self._cond.wait(remaining)
            return self._latest
