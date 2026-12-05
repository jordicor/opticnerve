"""Vision for the party games: players, motion, image settle and a covered lens.

Classic OpenCV on small frames from a FrameStream, no model download:

  HogPersonDetector  people boxes (HOG + linear SVM) with non-max suppression
  IouTracker         stable anonymous ids for boxes across the frames of one round
  SettleDetector     the image stopped moving after the head turned (video time)
  MotionMeter        changed pixels between consecutive gray, blurred frames
  NoiseCalibrator    global noise floor and per-player noise from a calibration freeze
  MotionJudge        a player is out when their motion stays over the limit for N frames
  LensCoverDetector  edge density collapsed on a still image: someone covered the lens

Detection is class-level only ("a person is here"); nobody is ever recognized.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from ..body import require_numpy
from ..errors import ConfigError
from ..vision import require_cv2

# Motion metric: a pixel changed when its blurred gray level moved more than this.
PIXEL_THRESHOLD = 18
BLUR_KERNEL = 7
# A player is out above max(threshold, noise_factor x own noise) for this many frames in a row.
DEFAULT_THRESHOLD = 0.04
NOISE_FACTOR = 3.0
CONSECUTIVE_FRAMES = 3
KIDS_SCALE = 1.5
# Settle: median over a grid of cells of the mean absolute frame difference (0..1).
SETTLE_THRESHOLD = 0.02
MOTION_THRESHOLD = 0.06
SETTLE_FRAMES = 3
MIN_STILL_SECONDS = 0.4
ENERGY_GRID = (8, 6)
# Lens cover: edge density below this share of the baseline view, on a still image.
LENS_COLLAPSE_RATIO = 0.25
LENS_FRAMES = 3
MIN_EDGE_BASELINE = 0.01
CANNY_LOW = 50
CANNY_HIGH = 150
# Detected boxes are widened a little so waving arms still count for their player.
BOX_MARGIN_X = 0.1
BOX_MARGIN_Y = 0.05
# Pixels covered by several boxes are ignored while a box keeps at least this exclusive share.
MIN_EXCLUSIVE_SHARE = 0.3
TRACK_IOU = 0.3
TRACK_MAX_MISSED = 2
NMS_IOU = 0.4
HOG_MIN_SCORE = 0.3
POSITIONS = ("left", "center", "right")


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in frame pixels; ``score`` is the detector confidence."""

    x: int
    y: int
    width: int
    height: int
    score: float = 1.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Box needs a positive size; got {self.width}x{self.height}")

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2.0

    def iou(self, other: "Box") -> float:
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.x + self.width, other.x + other.width)
        bottom = min(self.y + self.height, other.y + other.height)
        inter = max(0, right - left) * max(0, bottom - top)
        if inter == 0:
            return 0.0
        return inter / float(self.area + other.area - inter)

    def expanded(
        self, frame_width: int, frame_height: int, margin_x: float = BOX_MARGIN_X, margin_y: float = BOX_MARGIN_Y
    ) -> "Box":
        """Widened by the margins and clipped to the frame."""
        dx = int(round(self.width * margin_x))
        dy = int(round(self.height * margin_y))
        left = max(0, self.x - dx)
        top = max(0, self.y - dy)
        right = min(frame_width, self.x + self.width + dx)
        bottom = min(frame_height, self.y + self.height + dy)
        if right <= left or bottom <= top:
            raise ValueError(f"Box {self} lies outside the {frame_width}x{frame_height} frame")
        return Box(left, top, right - left, bottom - top, self.score)

    def as_dict(self) -> Dict[str, Any]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height, "score": round(float(self.score), 3)}


def position_label(box: Box, frame_width: int) -> str:
    """left / center / right third of the image (the camera's own left and right)."""
    third = frame_width / 3.0
    if box.center_x < third:
        return "left"
    if box.center_x >= 2.0 * third:
        return "right"
    return "center"


def non_max_suppression(boxes: Sequence[Box], iou_threshold: float = NMS_IOU) -> List[Box]:
    """Keep the best-scoring box of every group overlapping more than ``iou_threshold``."""
    kept: List[Box] = []
    for box in sorted(boxes, key=lambda item: (-item.score, item.x, item.y)):
        if all(box.iou(other) <= iou_threshold for other in kept):
            kept.append(box)
    return sorted(kept, key=lambda item: (item.center_x, item.y))


class PlayerDetector(Protocol):
    """Anything that finds people in a frame (HxWx3 BGR or HxW gray uint8)."""

    def detect(self, frame: Any) -> List[Box]: ...


class HogPersonDetector:
    """OpenCV's default HOG people detector: whole standing bodies of at least 64x128 pixels.

    On a 640x360 frame that is a person roughly 2-6 m from a Tapo C210; closer players get
    cut off by the frame and are no longer detected."""

    def __init__(
        self,
        min_score: float = HOG_MIN_SCORE,
        nms_iou: float = NMS_IOU,
        win_stride: int = 8,
        scale: float = 1.05,
    ):
        if not 0.0 < nms_iou < 1.0:
            raise ConfigError(f"HOG non-max suppression IoU must be in (0, 1); got {nms_iou}")
        if win_stride < 1 or scale <= 1.0:
            raise ConfigError(f"HOG needs win_stride >= 1 and scale > 1; got {win_stride}, {scale}")
        cv2 = require_cv2()
        self.min_score = min_score
        self.nms_iou = nms_iou
        self.win_stride = win_stride
        self.scale = scale
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: Any) -> List[Box]:
        np = require_numpy()
        rects, weights = self._hog.detectMultiScale(
            frame, winStride=(self.win_stride, self.win_stride), padding=(8, 8), scale=self.scale
        )
        scores = [float(value) for value in np.ravel(np.asarray(weights, dtype=float))]
        boxes = [
            Box(int(x), int(y), int(width), int(height), score)
            for (x, y, width, height), score in zip(rects, scores)
            if score >= self.min_score
        ]
        return non_max_suppression(boxes, self.nms_iou)


@dataclass
class Track:
    id: int
    box: Box
    hits: int = 1
    missed: int = 0
    score_total: float = 0.0

    @property
    def mean_score(self) -> float:
        return self.score_total / self.hits


class IouTracker:
    """Greedy IoU matching of detections to tracks; anonymous ids start at 1 and never repeat."""

    def __init__(self, iou_threshold: float = TRACK_IOU, max_missed: int = TRACK_MAX_MISSED):
        if not 0.0 < iou_threshold < 1.0:
            raise ConfigError(f"Tracker IoU threshold must be in (0, 1); got {iou_threshold}")
        if max_missed < 0:
            raise ConfigError(f"Tracker max_missed must be >= 0; got {max_missed}")
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    @property
    def tracks(self) -> List[Track]:
        return [self._tracks[key] for key in sorted(self._tracks)]

    def update(self, boxes: Sequence[Box]) -> Dict[int, Box]:
        """Feed one frame of detections; returns {track id: current box} of the live tracks."""
        pairs = sorted(
            (
                (box.iou(track.box), track_id, index)
                for track_id, track in self._tracks.items()
                for index, box in enumerate(boxes)
            ),
            key=lambda pair: (-pair[0], pair[1], pair[2]),
        )
        matched_tracks: set = set()
        matched_boxes: set = set()
        for overlap, track_id, index in pairs:
            if overlap < self.iou_threshold:
                break
            if track_id in matched_tracks or index in matched_boxes:
                continue
            track = self._tracks[track_id]
            track.box = boxes[index]
            track.hits += 1
            track.missed = 0
            track.score_total += boxes[index].score
            matched_tracks.add(track_id)
            matched_boxes.add(index)
        for track_id in list(self._tracks):
            if track_id in matched_tracks:
                continue
            track = self._tracks[track_id]
            track.missed += 1
            if track.missed > self.max_missed:
                del self._tracks[track_id]
        fresh = sorted((index for index in range(len(boxes)) if index not in matched_boxes), key=lambda i: boxes[i].center_x)
        for index in fresh:
            self._tracks[self._next_id] = Track(self._next_id, boxes[index], score_total=boxes[index].score)
            self._next_id += 1
        return {track.id: track.box for track in self.tracks}


def select_players(tracks: Sequence[Track], frames: int, max_players: int, min_share: float = 0.5) -> List[Box]:
    """Boxes of the tracks seen in at least ``min_share`` of the frames, best ``max_players``
    first, returned left to right."""
    if frames < 1 or max_players < 0:
        return []
    min_hits = max(1, math.ceil(frames * min_share))
    candidates = sorted((track for track in tracks if track.hits >= min_hits), key=lambda t: (-t.hits, -t.mean_score, t.id))
    return sorted((track.box for track in candidates[:max_players]), key=lambda box: (box.center_x, box.y))


def to_gray(frame: Any) -> Any:
    if frame.ndim == 2:
        return frame
    cv2 = require_cv2()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def gray_blurred(frame: Any, blur: int = BLUR_KERNEL) -> Any:
    return require_cv2().GaussianBlur(to_gray(frame), (blur, blur), 0)


def frame_energy(previous: Any, current: Any, grid: Tuple[int, int] = ENERGY_GRID) -> float:
    """Median over grid cells of the mean absolute difference (0..1) of two blurred gray frames.

    A turning head changes every cell; players walking in a few cells do not move the median."""
    cv2 = require_cv2()
    np = require_numpy()
    cells = cv2.resize(cv2.absdiff(previous, current), grid, interpolation=cv2.INTER_AREA)
    return float(np.median(cells)) / 255.0


def edge_density(frame: Any) -> float:
    """Share of Canny edge pixels; collapses when a hand or a finger covers the lens."""
    cv2 = require_cv2()
    np = require_numpy()
    edges = cv2.Canny(to_gray(frame), CANNY_LOW, CANNY_HIGH)
    return float(np.count_nonzero(edges)) / float(edges.size)


def percentile(values: Sequence[float], share: float) -> float:
    """Nearest-rank percentile (share in (0, 1]); 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(share * len(ordered)))
    return float(ordered[rank - 1])


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("median of no values")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


class SettleDetector:
    """Decides, in video time, that the image is stable after the head turned.

    Settled means ``stable_frames`` consecutive frame pairs with energy below ``threshold``
    while the body reports no head motion for more than ``min_still_seconds``. With
    ``require_motion`` the image must first be seen moving (energy at or above
    ``motion_threshold``), so a delayed stream still showing the old, still view does not
    count as settled."""

    def __init__(
        self,
        threshold: float = SETTLE_THRESHOLD,
        stable_frames: int = SETTLE_FRAMES,
        min_still_seconds: float = MIN_STILL_SECONDS,
        require_motion: bool = False,
        motion_threshold: float = MOTION_THRESHOLD,
    ):
        if not 0.0 < threshold < motion_threshold <= 1.0:
            raise ConfigError(
                f"Settle thresholds need 0 < threshold < motion_threshold <= 1; got {threshold}, {motion_threshold}"
            )
        if stable_frames < 1 or min_still_seconds < 0:
            raise ConfigError(
                f"Settle needs stable_frames >= 1 and min_still_seconds >= 0; got {stable_frames}, {min_still_seconds}"
            )
        self.threshold = threshold
        self.stable_frames = stable_frames
        self.min_still_seconds = min_still_seconds
        self.require_motion = require_motion
        self.motion_threshold = motion_threshold
        self.saw_motion = False
        self.stable = 0
        self.energy: Optional[float] = None
        self._previous: Any = None

    def update(self, frame: Any, seconds_since_motion: float) -> bool:
        current = gray_blurred(frame)
        previous, self._previous = self._previous, current
        if previous is None:
            return False
        self.energy = frame_energy(previous, current)
        if self.energy >= self.motion_threshold:
            self.saw_motion = True
        self.stable = self.stable + 1 if self.energy < self.threshold else 0
        if self.require_motion and not self.saw_motion:
            return False
        return self.stable >= self.stable_frames and seconds_since_motion > self.min_still_seconds


class BoxRegions:
    """Pixel regions of a fixed set of boxes in frames of one shape.

    Pixels inside several boxes belong to none of them while a box keeps at least
    MIN_EXCLUSIVE_SHARE of its area to itself, so a neighbour's motion does not count."""

    def __init__(self, boxes: Dict[int, Box], shape: Tuple[int, ...]):
        np = require_numpy()
        height, width = int(shape[0]), int(shape[1])
        owners = np.zeros((height, width), dtype=np.uint8)
        bounds: Dict[int, Tuple[slice, slice]] = {}
        for key, box in boxes.items():
            left, top = max(0, box.x), max(0, box.y)
            right, bottom = min(width, box.x + box.width), min(height, box.y + box.height)
            if right <= left or bottom <= top:
                raise ValueError(f"Box {box} lies outside the {width}x{height} frame")
            bounds[key] = (slice(top, bottom), slice(left, right))
            owners[top:bottom, left:right] += 1
        self._regions: Dict[int, Tuple[slice, slice, Any, int]] = {}
        for key, (rows, cols) in bounds.items():
            exclusive = owners[rows, cols] == 1
            area = int(exclusive.size)
            share = int(np.count_nonzero(exclusive))
            if share == area or share < MIN_EXCLUSIVE_SHARE * area:
                self._regions[key] = (rows, cols, None, area)
            else:
                self._regions[key] = (rows, cols, exclusive, share)

    def fractions(self, mask: Any) -> Dict[int, float]:
        """Share of changed pixels in each box (boolean mask of the whole frame)."""
        np = require_numpy()
        result: Dict[int, float] = {}
        for key, (rows, cols, exclusive, area) in self._regions.items():
            region = mask[rows, cols]
            changed = np.count_nonzero(region if exclusive is None else region & exclusive)
            result[key] = float(changed) / float(area)
        return result


class MotionMeter:
    """Boolean mask of the pixels that changed between consecutive gray, blurred frames."""

    def __init__(self, pixel_threshold: int = PIXEL_THRESHOLD, blur: int = BLUR_KERNEL):
        if not 0 < pixel_threshold < 255:
            raise ConfigError(f"Pixel threshold must be in (0, 255); got {pixel_threshold}")
        if blur < 1 or blur % 2 == 0:
            raise ConfigError(f"Blur kernel must be an odd positive size; got {blur}")
        self.pixel_threshold = pixel_threshold
        self.blur = blur
        self._previous: Any = None

    def reset(self) -> None:
        self._previous = None

    def update(self, frame: Any) -> Optional[Any]:
        """The changed-pixel mask against the previous frame (None for the first frame)."""
        current = gray_blurred(frame, self.blur)
        previous, self._previous = self._previous, current
        if previous is None:
            return None
        return require_cv2().absdiff(previous, current) > self.pixel_threshold


def global_fraction(mask: Any) -> float:
    return float(require_numpy().count_nonzero(mask)) / float(mask.size)


@dataclass(frozen=True)
class NoiseCalibration:
    """Noise measured while everybody stood still: the whole-frame floor and each player's noise."""

    floor: float
    player_noise: Dict[int, float]
    boxes: Dict[int, Box]
    reference_noise: float
    capped: Tuple[int, ...]
    samples: int

    def noise_for(self, box: Box, min_iou: float = TRACK_IOU) -> float:
        """Noise of the calibrated player overlapping ``box`` the most, else the loudest player's."""
        best_iou, best_key = 0.0, None
        for key, reference in sorted(self.boxes.items()):
            overlap = box.iou(reference)
            if overlap > best_iou:
                best_iou, best_key = overlap, key
        if best_key is not None and best_iou >= min_iou:
            return self.player_noise[best_key]
        return self.reference_noise

    def as_dict(self) -> Dict[str, Any]:
        return {
            "floor": round(self.floor, 5),
            "player_noise": {str(key): round(value, 5) for key, value in sorted(self.player_noise.items())},
            "reference_noise": round(self.reference_noise, 5),
            "capped_players": list(self.capped),
            "samples": self.samples,
        }


class NoiseCalibrator:
    """Collects changed-pixel masks of a calibration freeze for the setup players' boxes."""

    def __init__(self, boxes: Dict[int, Box], shape: Tuple[int, ...]):
        self.boxes = dict(boxes)
        self._regions = BoxRegions(self.boxes, shape)
        self._global: List[float] = []
        self._players: Dict[int, List[float]] = {key: [] for key in self.boxes}

    @property
    def samples(self) -> int:
        return len(self._global)

    def add(self, mask: Any) -> None:
        self._global.append(global_fraction(mask))
        for key, value in self._regions.fractions(mask).items():
            self._players[key].append(value)

    def result(self, cap: float) -> NoiseCalibration:
        """Floor = median whole-frame share; player noise = p95 of (box share - floor), capped at
        ``cap`` so a player who fidgeted during calibration does not become untouchable."""
        if not self._global:
            raise RuntimeError("Noise calibration got no frame pairs; the video stream delivered too few frames")
        floor = median(self._global)
        noise: Dict[int, float] = {}
        capped: List[int] = []
        for key, values in sorted(self._players.items()):
            value = percentile([max(0.0, item - floor) for item in values], 0.95)
            if value > cap:
                capped.append(key)
                value = cap
            noise[key] = value
        return NoiseCalibration(
            floor=floor,
            player_noise=noise,
            boxes=self.boxes,
            reference_noise=max(noise.values(), default=0.0),
            capped=tuple(capped),
            samples=len(self._global),
        )


@dataclass(frozen=True)
class JudgeSettings:
    threshold: float = DEFAULT_THRESHOLD
    noise_factor: float = NOISE_FACTOR
    consecutive: int = CONSECUTIVE_FRAMES
    kids: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ConfigError(f"--threshold must be in (0, 1); got {self.threshold}")
        if self.noise_factor < 0:
            raise ConfigError(f"Noise factor must be >= 0; got {self.noise_factor}")
        if self.consecutive < 1:
            raise ConfigError(f"Consecutive frames must be >= 1; got {self.consecutive}")

    @property
    def scale(self) -> float:
        return KIDS_SCALE if self.kids else 1.0


class MotionJudge:
    """Judges one freeze. A player's motion is their box's changed-pixel share minus the
    calibration floor; they are out once it stays above max(threshold, noise_factor x own
    noise) for ``consecutive`` frames in a row. Kids mode scales both by KIDS_SCALE."""

    def __init__(self, players: Dict[int, Box], calibration: NoiseCalibration, settings: JudgeSettings, shape: Tuple[int, ...]):
        scale = settings.scale
        self.settings = settings
        self.floor = calibration.floor
        self.limits = {
            key: max(settings.threshold * scale, settings.noise_factor * scale * calibration.noise_for(box))
            for key, box in players.items()
        }
        self.peaks = {key: 0.0 for key in players}
        self.out: Dict[int, float] = {}
        self._streaks = {key: 0 for key in players}
        self._regions = BoxRegions(players, shape)

    def update(self, mask: Any) -> List[int]:
        """Feed one changed-pixel mask; returns the players eliminated by this frame."""
        eliminated: List[int] = []
        for key, fraction in sorted(self._regions.fractions(mask).items()):
            if key in self.out:
                continue
            metric = max(0.0, fraction - self.floor)
            self.peaks[key] = max(self.peaks[key], metric)
            self._streaks[key] = self._streaks[key] + 1 if metric > self.limits[key] else 0
            if self._streaks[key] >= self.settings.consecutive:
                self.out[key] = metric
                eliminated.append(key)
        return eliminated


class LensCoverDetector:
    """A hand on the lens blurs the whole view: edge density drops below ``collapse_ratio`` of
    the baseline view while the image stays still, for ``consecutive`` frames in a row."""

    def __init__(
        self,
        baseline: float,
        collapse_ratio: float = LENS_COLLAPSE_RATIO,
        consecutive: int = LENS_FRAMES,
        still_threshold: float = SETTLE_THRESHOLD,
        min_baseline: float = MIN_EDGE_BASELINE,
    ):
        if not 0.0 < collapse_ratio < 1.0 or consecutive < 1:
            raise ConfigError(
                f"Lens cover needs 0 < collapse_ratio < 1 and consecutive >= 1; got {collapse_ratio}, {consecutive}"
            )
        if baseline < min_baseline:
            raise RuntimeError(
                f"The view has too few edges to notice a covered lens (edge density {baseline:.4f} < {min_baseline}); "
                "add light or aim the camera at a more detailed scene"
            )
        self.baseline = baseline
        self.collapse_ratio = collapse_ratio
        self.consecutive = consecutive
        self.still_threshold = still_threshold
        self.streak = 0
        self.density: Optional[float] = None
        self._previous: Any = None

    @classmethod
    def from_frames(cls, frames: Sequence[Any], **kwargs: Any) -> "LensCoverDetector":
        return cls(median([edge_density(frame) for frame in frames]), **kwargs)

    def reset(self) -> None:
        """Forget the previous frame and the streak (the view changed while frames were skipped)."""
        self.streak = 0
        self._previous = None

    def update(self, frame: Any) -> bool:
        self.density = edge_density(frame)
        current = gray_blurred(frame)
        previous, self._previous = self._previous, current
        still = previous is not None and frame_energy(previous, current) < self.still_threshold
        collapsed = self.density < self.collapse_ratio * self.baseline
        self.streak = self.streak + 1 if collapsed and still else 0
        return self.streak >= self.consecutive
