"""Local visual orientation against saved source frames, without a learned model or cloud call.

SIFT landmarks describe room texture, not object identities. A robust angular fit
checks the view against the saved camera geometry. This is not 3D localization:
translation, darkness, occlusion, and repeated patterns can leave it unknown.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Sequence, Tuple

from .camera_model import CameraModel, Frame, Pose, directions, features

MIN_INLIERS = 30
MAX_ERROR_DEGREES = 1.5
ORIENTATION_TOLERANCE = 8.0


def _landmarks(image: Any, model: CameraModel, excluded: Sequence[Dict[str, Any]] = ()) -> Tuple[Any, Any]:
    import numpy as np

    points, descriptors = features([Frame(0, 0, 0, image)], model)[0]
    if descriptors is None:
        return points, descriptors
    h, w = image.shape[:2]
    keep = np.ones(len(points), dtype=bool)
    for item in excluded:
        y0, x0, y1, x1 = item["box"]
        keep &= ~(
            (points[:, 0] >= (x0 - 0.02) * w)
            & (points[:, 0] <= (x1 + 0.02) * w)
            & (points[:, 1] >= (y0 - 0.02) * h)
            & (points[:, 1] <= (y1 + 0.02) * h)
        )
    return points[keep], descriptors[keep]


def _rotation(a: Any, b: Any) -> Any:
    import numpy as np

    u, _, vt = np.linalg.svd(a.T @ b)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def locate(
    image: Any,
    position: Tuple[float, float],
    model: CameraModel,
    stops: Sequence[Dict[str, Any]],
    read_image: Callable[[Dict[str, Any]], Any],
) -> Dict[str, Any]:
    """Return matched, misaligned, or unknown, with the evidence used. Never guess a pose."""
    import cv2
    import numpy as np

    unknown: Dict[str, Any] = {"status": "unknown", "reason": "No sufficiently broad, consistent landmark match"}
    points, descriptors = _landmarks(image, model)
    if descriptors is None or len(descriptors) < MIN_INLIERS:
        return unknown
    h, w = image.shape[:2]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    candidates = []
    for stop in stops:
        reference = read_image(stop)
        rh, rw = reference.shape[:2]
        # People and changing screen content are not room anchors.
        excluded = stop["persons"] + [t for t in stop["things"] if t["label"].split()[-1] in {"tv", "screen", "monitor"}]
        rp, rd = _landmarks(reference, model, excluded)
        if rd is None or len(rd) < MIN_INLIERS:
            continue
        good = [
            m
            for pair in matcher.knnMatch(descriptors, rd, k=2)
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < 0.7 * n.distance
        ]
        if len(good) < MIN_INLIERS:
            continue
        a = np.float64([points[m.queryIdx] for m in good])
        b = np.float64([rp[m.trainIdx] for m in good])
        ra, rb = model.rays(a, w, h), model.rays(b, rw, rh)
        _, mask = cv2.findHomography(ra[:, :2] / ra[:, 2:], rb[:, :2] / rb[:, 2:], cv2.RANSAC, 0.012)
        if mask is None or int(mask.sum()) < MIN_INLIERS:
            continue
        keep = mask.ravel().astype(bool)
        world = rb @ Pose(stop["yaw"], stop["pitch"]).rotation().T
        transform = _rotation(ra[keep], world[keep])
        errors = np.degrees(np.arccos(np.clip(np.sum((ra @ transform) * world, axis=1), -1, 1)))
        keep &= errors < MAX_ERROR_DEGREES
        if int(keep.sum()) < MIN_INLIERS:
            continue
        # A tiny patch or one repeated edge cannot establish room orientation.
        area = cv2.contourArea(cv2.convexHull(a[keep].astype(np.float32))) / (w * h)
        if area < 0.04 or np.ptp(a[keep, 0]) < w * 0.2 or np.ptp(a[keep, 1]) < h * 0.18:
            continue
        transform = _rotation(ra[keep], world[keep])
        error = np.degrees(np.arccos(np.clip(np.sum((ra[keep] @ transform) * world[keep], axis=1), -1, 1)))
        if float(np.median(error)) > 0.6:
            continue
        yaw, pitch = directions(transform[2:3])[0]
        # The stored pose includes the scan's calibration nudge. Carry that same
        # correction into the expected current pose; it is not evidence of movement.
        reference_head = Pose(*model.head_angles(*stop["reached"], stop["approach"])).rotation()
        correction = Pose(stop["yaw"], stop["pitch"]).rotation() @ reference_head.T
        candidates.append(
            (
                int(keep.sum()),
                transform,
                {
                    "reference": stop["file"],
                    "inliers": int(keep.sum()),
                    "image_share": round(area, 3),
                    "median_error_deg": round(float(np.median(error)), 3),
                    "yaw": round(float(yaw), 2),
                    "pitch": round(float(pitch), 2),
                },
                correction,
            )
        )
    if not candidates:
        return unknown
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, transform, evidence, correction = candidates[0]
    for other_score, other_transform, _, _ in candidates[1:]:
        difference = math.degrees(math.acos(float(np.clip((np.trace(transform.T @ other_transform) - 1) / 2, -1, 1))))
        if other_score >= score * 0.6 and difference > ORIENTATION_TOLERANCE:
            return {"status": "unknown", "reason": "Strong landmark matches disagree; rescan before trusting old directions"}
    expected = correction @ Pose(*model.head_angles(*position)).rotation()
    gap = math.degrees(math.acos(float(np.clip((np.trace(expected @ transform) - 1) / 2, -1, 1))))
    return {
        "status": "matched" if gap <= ORIENTATION_TOLERANCE else "misaligned",
        "orientation_error_deg": round(gap, 2),
        **evidence,
        "note": "Visual orientation only; this does not prove the camera has stayed at the same physical location",
    }
