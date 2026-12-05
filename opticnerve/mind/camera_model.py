"""Where the camera looks: its lens, how its head turns, and the pose of every frame of a scan.

The model, one per camera model (MODELS: a C210 and a C200 measured on 2026-11-20; docs: brains.md "The panorama"):
  lens   Brown radial distortion (k1, k2), focal length ``f_norm`` times the image width and a
         principal point a little off the middle (``cx_off``, ``cy_off``, in widths); about 84
         degrees from edge to edge on a C210. Resolution-independent: the 640x360 sensor stream and the
         1920x1080 main stream frame the same view.
  head   ``pan_deg`` and ``tilt_deg`` degrees per position unit (pan_deg negative on a C200: its +pan looks
         right), ``tilt_zero`` the pitch of tilt 0,
         and gear ``backlash``: arriving with the pan rising lands backlash/2 short of where
         arriving with it falling lands (the two differ by about 3.8 degrees on a C210).
  world  yaw grows to the left (like a C210's pan), pitch grows up; a frame's camera-to-world rotation is
         R_y(yaw) @ R_x(pitch). A lean of the whole mount turns every frame alike and cancels out
         of everything measured here, so it is not modeled.

A C210's head reports the commanded position, not the real one; a C200's reports where it is, in whole
degrees, and scans keep that (panorama.Tile.reached). Either way where a frame really looks comes from
the picture: refine_poses() matches features between overlapping frames of a scan and nudges
each frame's yaw and pitch (a weak prior keeps them near the model's prediction; frames of blank
walls keep it). About 0.15 degrees of agreement between frames, against 1.2 with the model alone and
5.5 with a plain 82-degree pinhole (panorama lab, 2026-11-20).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..errors import ConfigError
from ..proc import uv_sync_hint

# Features are found at this width at most (pixels are mapped back to the frame's own size).
FEATURE_WIDTH = 1280
FEATURES_PER_FRAME = 4000
MATCH_RATIO = 0.75
MIN_MATCHES = 25
MAX_MATCHES_PER_PAIR = 300
# Frames whose views may overlap: closer than this in yaw and pitch (degrees).
PAIR_YAW_DEGREES = 70.0
PAIR_PITCH_DEGREES = 45.0
# Pose refinement: a weak pull back to the model (1 degree costs as much as 2 pixels of disagreement),
# at most this far from it.
NUDGE_PRIOR_PX_PER_DEGREE = 2.0
MAX_NUDGE_DEGREES = 6.0
# The model is never this far off: a match the model's poses disagree with by more is a false one (a bare
# wall's glow or a repeated window pane matched to the wrong one; seen 2026-11-20, 16 degrees off).
MATCH_GATE_DEGREES = 6.0
POCKET3_TILT_TRAVEL = (-65, 90)


@dataclass(frozen=True)
class CameraModel:
    f_norm: float = 0.71694
    k1: float = -0.34533
    k2: float = 0.07408
    cx_off: float = -0.02065
    cy_off: float = 0.00686
    pan_deg: float = 169.44655
    tilt_deg: float = 31.0411
    tilt_zero: float = 15.96752
    backlash: float = -3.80714

    @property
    def left_pan_limit(self) -> int:
        """Absolute pan at the left end of travel. World yaw increases to the left."""
        return 1 if self.pan_deg > 0 else -1

    @property
    def tilt_limits(self) -> Tuple[float, float]:
        """Usable normalized tilt travel, including bodies whose USB range is overstated."""
        return (POCKET3_TILT_TRAVEL[0] / 90, 1.0) if self == POCKET3 else (-1.0, 1.0)

    def k(self, width: int, height: int) -> Any:
        np = _numpy()
        f = self.f_norm * width
        return np.array(
            [[f, 0.0, width / 2.0 + self.cx_off * width], [0.0, f, height / 2.0 + self.cy_off * width], [0.0, 0.0, 1.0]]
        )

    def dist(self) -> Any:
        return _numpy().array([self.k1, self.k2, 0.0, 0.0])

    def head_angles(self, pan: float, tilt: float, approach: int = 0) -> Tuple[float, float]:
        """(yaw, pitch) degrees the head looks at for a position; ``approach`` +1 when the pan rose to
        get there, -1 when it fell, 0 when unknown (half way)."""
        return pan * self.pan_deg + approach * self.backlash / 2.0, tilt * self.tilt_deg + self.tilt_zero

    def head_position(self, yaw: float, pitch: float) -> Tuple[float, float]:
        """The head position (pan, tilt) that looks at (yaw, pitch), not clamped."""
        yaw = (yaw + 180.0) % 360.0 - 180.0
        return yaw / self.pan_deg, (pitch - self.tilt_zero) / self.tilt_deg

    def rays(self, points: Any, width: int, height: int) -> Any:
        """Unit camera-frame rays (N x 3) of distorted pixel points (N x 2) of a width x height frame."""
        cv2, np = _vision()
        norm = cv2.undistortPointsIter(
            np.asarray(points, np.float64).reshape(-1, 1, 2),
            self.k(width, height),
            self.dist(),
            None,
            None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9),
        ).reshape(-1, 2)
        v = np.hstack([norm, np.ones((len(norm), 1))])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def project(self, cam: Any, width: int, height: int) -> Any:
        """Distorted pixels (N x 2) of camera-frame directions (N x 3); NaN behind the camera."""
        np = _numpy()
        cam = np.asarray(cam, np.float64)
        z = cam[:, 2]
        ok = z > 1e-3
        safe = np.where(ok, z, 1.0)
        x, y = cam[:, 0] / safe, cam[:, 1] / safe
        r2 = x * x + y * y
        factor = 1 + self.k1 * r2 + self.k2 * r2 * r2
        k = self.k(width, height)
        u = np.where(ok, k[0, 0] * x * factor + k[0, 2], np.nan)
        v = np.where(ok, k[1, 1] * y * factor + k[1, 2], np.nan)
        return np.stack([u, v], 1)

    def to_dict(self) -> Dict[str, float]:
        return {key: round(value, 6) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CameraModel":
        try:
            return cls(**{key: float(data[key]) for key in asdict(cls())})
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid camera model: {data!r} ({exc}). Delete the panorama and scan again.") from exc


C210 = CameraModel()
# Measured on a C200 on 2026-11-20 (42 + 16 stops by night, matches gated by the model; 0.46 degrees
# from the head position alone on the held-out scan). Its +pan looks right, so its degrees per pan unit are
# negative; it reports where its head is (in whole degrees), and the bridge reads its own -170..170, -32..35 range.
C200 = CameraModel(
    f_norm=0.72532,
    k1=-0.34054,
    k2=0.06703,
    cx_off=-0.01852,
    cy_off=0.01968,
    pan_deg=-170.14072,
    tilt_deg=33.82737,
    tilt_zero=14.49502,
    backlash=5.68536,
)
# The measured models, by the camera model a profile names ("model" in cameras.json, OPTICNERVE_CAMERA_MODEL).
# Pocket USB 1080p, 1x, measured 2026-11-23: nine views fit the lens, two held-out
# views have 17.5 px median disagreement before per-scan pose refinement. Head units
# are degrees; +pan looks right. No wide-angle accessory or active tracking.
POCKET3 = CameraModel(
    f_norm=0.568917, k1=-0.012955, k2=-0.010193, cx_off=0, cy_off=0, pan_deg=-125, tilt_deg=90, tilt_zero=0, backlash=0
)
MODELS: Dict[str, CameraModel] = {"C210": C210, "C200": C200, "POCKET3": POCKET3}


def model_named(name: str) -> CameraModel:
    """The measured model of a camera model ("C210"...); a ConfigError names the ones there are."""
    try:
        return MODELS[name.strip().upper()]
    except KeyError:
        known = ", ".join(sorted(MODELS))
        raise ConfigError(
            f"No measured lens and head model for camera model {name!r} (known: {known}). Set OPTICNERVE_CAMERA_MODEL, "
            'or "model" in the camera\'s cameras.json profile, to the nearest one.'
        ) from None


@dataclass(frozen=True)
class Pose:
    """Where one frame looks: the head's (yaw, pitch) by the model plus the nudge its pixels asked for."""

    yaw: float
    pitch: float

    def rotation(self) -> Any:
        return rotation(self.yaw, self.pitch)


@dataclass
class Frame:
    """One frame of a scan for pose refinement: its picture, the head position and how it was reached."""

    pan: float
    tilt: float
    approach: int
    image: Any
    pose: Optional[Pose] = None
    nudge: Tuple[float, float] = field(default=(0.0, 0.0))


def _vision() -> Tuple[Any, Any]:
    from ..pet.senses import require_vision

    return require_vision()


def _numpy() -> Any:
    return _vision()[1]


def rotation(yaw: float, pitch: float) -> Any:
    np = _numpy()
    y, p = math.radians(yaw), math.radians(pitch)
    ry = np.array([[math.cos(y), 0.0, -math.sin(y)], [0.0, 1.0, 0.0], [math.sin(y), 0.0, math.cos(y)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]])
    return ry @ rx


def directions(world: Any) -> Any:
    """(yaw, pitch) degrees of world directions (N x 3)."""
    np = _numpy()
    yaw = np.degrees(np.arctan2(-world[:, 0], world[:, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-world[:, 1], -1.0, 1.0)))
    return np.stack([yaw, pitch], 1)


def approaches(positions: Sequence[Tuple[float, float]], start_pan: Optional[float] = None) -> List[int]:
    """How the pan got to each position of a sequence (+1 rising, -1 falling); a stop reached by a tilt
    move keeps the way the pan last moved; 0 for the first when ``start_pan`` is unknown."""
    out, previous, way = [], start_pan, 0
    for pan, _ in positions:
        if previous is not None and pan != previous:
            way = 1 if pan > previous else -1
        out.append(way)
        previous = pan
    return out


def pose_of(model: CameraModel, frame: Frame) -> Pose:
    yaw, pitch = model.head_angles(frame.pan, frame.tilt, frame.approach)
    return Pose(yaw + frame.nudge[0], pitch + frame.nudge[1])


def yaw_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def features(frames: Sequence[Frame], model: CameraModel) -> List[Tuple[Any, Any]]:
    """SIFT points (in each frame's own pixels) and descriptors; the camera's clock and logo are left out."""
    cv2, np = _vision()
    sift = cv2.SIFT_create(nfeatures=FEATURES_PER_FRAME)
    out = []
    for frame in frames:
        h, w = frame.image.shape[:2]
        scale = min(1.0, FEATURE_WIDTH / w)
        gray = cv2.cvtColor(cv2.resize(frame.image, (round(w * scale), round(h * scale))), cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = sift.detectAndCompute(gray, overlay_mask(gray.shape[1], gray.shape[0], model))
        out.append((np.array([kp.pt for kp in keypoints], np.float32).reshape(-1, 2) / scale, descriptors))
    return out


def overlay_mask(width: int, height: int, model: CameraModel) -> Any:
    """255 where a frame shows the room: the C210 burns its clock (top left) and logo (bottom left) in."""
    np = _numpy()
    mask = np.full((height, width), 255, np.uint8)
    if model == POCKET3:
        return mask  # USB frames have no Tapo clock or logo to remove.
    mask[: int(height * 0.085), : int(width * 0.47)] = 0
    mask[int(height * 0.87) :, : int(width * 0.14)] = 0
    return mask


def matches(frames: Sequence[Frame], model: CameraModel, seed: int = 1) -> List[Tuple[int, int, Any, Any]]:
    """Matched point pairs (i, j, points in i, points in j) between frames whose views overlap."""
    cv2, np = _vision()
    rng = np.random.default_rng(seed)
    feats = features(frames, model)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    poses = [pose_of(model, frame) for frame in frames]
    pairs = []
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            if (
                yaw_gap(poses[i].yaw, poses[j].yaw) > PAIR_YAW_DEGREES
                or abs(poses[i].pitch - poses[j].pitch) > PAIR_PITCH_DEGREES
            ):
                continue
            (a, da), (b, db) = feats[i], feats[j]
            if da is None or db is None or len(da) < 10 or len(db) < 10:
                continue
            good = [
                m for m, n in (x for x in matcher.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < MATCH_RATIO * n.distance
            ]
            if len(good) < MIN_MATCHES:
                continue
            pa = np.float32([a[m.queryIdx] for m in good])
            pb = np.float32([b[m.trainIdx] for m in good])
            _, inliers = cv2.findHomography(pa, pb, cv2.RANSAC, 18.0)
            if inliers is None or int(inliers.sum()) < MIN_MATCHES:
                continue
            keep = inliers.ravel().astype(bool)
            pa, pb = pa[keep], pb[keep]
            keep = _plausible(frames[i], frames[j], pa, pb, poses[i], poses[j], model)
            if int(keep.sum()) < MIN_MATCHES:
                continue
            pa, pb = pa[keep], pb[keep]
            if len(pa) > MAX_MATCHES_PER_PAIR:
                pick = rng.choice(len(pa), MAX_MATCHES_PER_PAIR, replace=False)
                pa, pb = pa[pick], pb[pick]
            pairs.append((i, j, pa, pb))
    return pairs


def _plausible(a: Frame, b: Frame, pa: Any, pb: Any, pose_a: Pose, pose_b: Pose, model: CameraModel) -> Any:
    """Which matches the model's poses agree with to within MATCH_GATE_DEGREES, both ways."""
    np = _numpy()
    ha, wa = a.image.shape[:2]
    hb, wb = b.image.shape[:2]
    ra, rb = pose_a.rotation(), pose_b.rotation()
    into_b = np.linalg.norm(model.project(model.rays(pa, wa, ha) @ ra.T @ rb, wb, hb) - pb, axis=1)
    into_a = np.linalg.norm(model.project(model.rays(pb, wb, hb) @ rb.T @ ra, wa, ha) - pa, axis=1)
    gate_a, gate_b = (MATCH_GATE_DEGREES * math.radians(1.0) * model.f_norm * width for width in (wa, wb))
    return (np.nan_to_num(into_b, nan=np.inf) <= gate_b) & (np.nan_to_num(into_a, nan=np.inf) <= gate_a)


def reprojection(frames: Sequence[Frame], pairs, model: CameraModel, poses: Sequence[Pose]) -> Any:
    """Pixel errors of every match projected into the other frame, both ways (a point behind the other
    camera counts as a whole frame width, never as zero)."""
    np = _numpy()
    out = []
    for i, j, pa, pb in pairs:
        hi, wi = frames[i].image.shape[:2]
        hj, wj = frames[j].image.shape[:2]
        ri, rj = poses[i].rotation(), poses[j].rotation()
        wa = model.rays(pa, wi, hi) @ ri.T
        wb = model.rays(pb, wj, hj) @ rj.T
        into_j = model.project(wa @ rj, wj, hj) - pb
        into_i = model.project(wb @ ri, wi, hi) - pa
        out.append(np.nan_to_num(np.concatenate([into_j, into_i]).ravel(), nan=float(max(wi, wj))))
    return np.concatenate(out) if out else np.zeros(0)


def refine_poses(frames: Sequence[Frame], model: CameraModel, free: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Nudge the poses of ``free`` frames (all the linked ones by default) so matched
    features agree; sets each frame's ``nudge`` and ``pose``. Returns a summary (pairs, median pixel
    disagreement before and after)."""
    np = _numpy()
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError(f"Missing scipy. Install the optional extra: {uv_sync_hint('vision')}") from exc

    pairs = matches(frames, model)
    linked = sorted({i for i, _, _, _ in pairs} | {j for _, j, _, _ in pairs})
    # No frame is held still: the matches set where frames look relative to each other, and the pull back
    # to the model sets where they all look (the model's errors average out over the frames).
    movable = linked if free is None else [i for i in free if i in linked]

    def poses_for(x: Any) -> List[Pose]:
        nudges = {index: (x[2 * k], x[2 * k + 1]) for k, index in enumerate(movable)}
        out = []
        for index, frame in enumerate(frames):
            base = pose_of(model, replace(frame, nudge=(0.0, 0.0)))
            dy, dp = nudges.get(index, frame.nudge if free is not None else (0.0, 0.0))
            out.append(Pose(base.yaw + dy, base.pitch + dp))
        return out

    start = np.zeros(2 * len(movable))
    before = reprojection(frames, pairs, model, poses_for(start)) if pairs else np.zeros(0)
    if movable:
        result = least_squares(
            lambda x: np.concatenate([reprojection(frames, pairs, model, poses_for(x)), NUDGE_PRIOR_PX_PER_DEGREE * x]),
            start,
            bounds=([-MAX_NUDGE_DEGREES] * len(start), [MAX_NUDGE_DEGREES] * len(start)),
            loss="soft_l1",
            f_scale=3.0,
        )
        solution = result.x
    else:
        solution = start
    poses = poses_for(solution)
    after = reprojection(frames, pairs, model, poses) if pairs else np.zeros(0)
    for index, frame in enumerate(frames):
        frame.pose = poses[index]
        base = pose_of(model, replace(frame, nudge=(0.0, 0.0)))
        frame.nudge = (poses[index].yaw - base.yaw, poses[index].pitch - base.pitch)

    def median_px(errors: Any) -> Optional[float]:
        if not len(errors):
            return None
        return round(float(np.median(np.linalg.norm(errors.reshape(-1, 2), axis=1))), 2)

    return {
        "pairs": len(pairs),
        "refined": len(movable),
        "median_px_before": median_px(before),
        "median_px_after": median_px(after),
    }


def box_directions(model: CameraModel, pose: Pose, box: Sequence[float], width: int, height: int) -> Tuple[Any, Any]:
    """(center, corners) (yaw, pitch) degrees of a box (ymin, xmin, ymax, xmax, 0..1) in a frame."""
    np = _numpy()
    y0, x0, y1, x1 = box
    points = np.array([[(x0 + x1) / 2, (y0 + y1) / 2], [x0, y0], [x1, y0], [x0, y1], [x1, y1]]) * [width, height]
    world = model.rays(points, width, height) @ pose.rotation().T
    found = directions(world)
    return found[0], found[1:]
