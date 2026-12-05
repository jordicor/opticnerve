"""The panorama picture: every frame of a scan drawn where it looks, as one equirectangular image.

Each frame is warped onto a yaw x pitch canvas (yaw +180 at the left edge, so the picture reads left
to right as the head turns right) through the camera model and its refined pose. Where frames
overlap one is chosen per region: OpenCV's graph-cut seams (color and gradient cost) and block
exposure gains, both worked out at SEAM_SCALE of the picture's density, then a multi-band blend at
PIXELS_PER_DEGREE hides the seams without the ghosts a plain fade leaves of people who moved
between frames (panorama lab, 2026-11-20: 20 to 60 percent sharper than a feathered blend). The
canvas wraps at +-180 degrees, where the two ends of the head's travel overlap. The picture is
cropped to the rows the scan covers. It is for people to look at; places and change checks work
on the original frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from .camera_model import CameraModel, Pose, overlay_mask, rotation

PIXELS_PER_DEGREE = 16.0
# Seams and exposure gains are worked out on a smaller canvas (4 px/degree for 16), gains per block of this size.
SEAM_SCALE = 0.25
GAIN_BLOCK_DEGREES = 16.0
BANDS = 5
BACKGROUND = 40


@dataclass(frozen=True)
class Canvas:
    px_per_deg: float
    pitch_top: float
    pitch_span: float

    @property
    def size(self) -> Tuple[int, int]:
        return round(360.0 * self.px_per_deg), round(self.pitch_span * self.px_per_deg)

    def at(self, px_per_deg: float) -> "Canvas":
        return Canvas(px_per_deg, self.pitch_top, self.pitch_span)

    def point(self, yaw: float, pitch: float) -> Tuple[int, int]:
        """Canvas pixel of a direction (degrees)."""
        x = ((180.0 - yaw) % 360.0) * self.px_per_deg
        return int(x), int((self.pitch_top - pitch) * self.px_per_deg)


@dataclass
class Warp:
    """One frame on the canvas: its window (x0 may run past the canvas edges: columns wrap)."""

    x0: int
    y0: int
    image: Any
    weight: Any


def _vision() -> Tuple[Any, Any]:
    from ..pet.senses import require_vision

    return require_vision()


def frame_window(model: CameraModel, pose: Pose, width: int, height: int) -> Tuple[float, float, float, float]:
    """(left yaw, right yaw, top pitch, bottom pitch) a frame reaches; left may exceed 180, right go below -180."""
    _, np = _vision()
    t = np.linspace(0, 1, 41)
    border = np.concatenate(
        [np.stack([t * (width - 1), np.zeros_like(t)], 1), np.stack([t * (width - 1), np.full_like(t, height - 1)], 1),
         np.stack([np.zeros_like(t), t * (height - 1)], 1), np.stack([np.full_like(t, width - 1), t * (height - 1)], 1)]
    )  # fmt: skip
    world = model.rays(border, width, height) @ pose.rotation().T
    lon = np.degrees(np.arctan2(-world[:, 0], world[:, 2]))
    lat = np.degrees(np.arcsin(np.clip(-world[:, 1], -1, 1)))
    rel = (lon - pose.yaw + 180.0) % 360.0 - 180.0
    left, right = pose.yaw + float(rel.max()), pose.yaw + float(rel.min())
    top, bottom = float(lat.max()), float(lat.min())
    # A pole inside the image is not on its border: it reaches every longitude.
    poles = np.array([[0, -1, 0], [0, 1, 0]]) @ pose.rotation()
    pixels = model.project(poles, width, height)
    for index, (u, v) in enumerate(pixels):
        if 0 <= u <= width - 1 and 0 <= v <= height - 1:
            left, right = pose.yaw + 180, pose.yaw - 180
            if index == 0:
                top = 90.0
            else:
                bottom = -90.0
    return left, right, top, bottom


def canvas_for(model: CameraModel, frames: Sequence[Tuple[Any, Pose]], px_per_deg: float = PIXELS_PER_DEGREE) -> Canvas:
    """A canvas just tall enough for the frames' pitches."""
    tops, bottoms = [], []
    for image, pose in frames:
        _, _, top, bottom = frame_window(model, pose, image.shape[1], image.shape[0])
        tops.append(top)
        bottoms.append(bottom)
    top, bottom = min(90, math.ceil(max(tops)) + 1), max(-90, math.floor(min(bottoms)) - 1)
    return Canvas(px_per_deg, float(top), float(top - bottom))


def warp(model: CameraModel, image: Any, pose: Pose, canvas: Canvas) -> Warp:
    cv2, np = _vision()
    h, w = image.shape[:2]
    left, right, top, bottom = frame_window(model, pose, w, h)
    x0 = math.floor((180.0 - left - 1.0) * canvas.px_per_deg)
    x1 = math.ceil((180.0 - right + 1.0) * canvas.px_per_deg)
    x1 = min(x1, x0 + canvas.size[0])
    y0 = max(0, math.floor((canvas.pitch_top - top - 1.0) * canvas.px_per_deg))
    y1 = min(canvas.size[1], math.ceil((canvas.pitch_top - bottom + 1.0) * canvas.px_per_deg))
    lon = np.radians(180.0 - (np.arange(x0, x1) + 0.5) / canvas.px_per_deg)
    lat = np.radians(canvas.pitch_top - (np.arange(y0, y1) + 0.5) / canvas.px_per_deg)
    lon, lat = np.meshgrid(lon, lat)
    dirs = np.stack([-np.sin(lon) * np.cos(lat), -np.sin(lat), np.cos(lon) * np.cos(lat)], axis=-1).astype(np.float32)
    cam = dirs @ rotation(pose.yaw, pose.pitch).astype(np.float32)  # rows: R^T d
    z = cam[..., 2]
    ok = z > 0.1
    safe = np.where(ok, z, 1.0)
    x, y = cam[..., 0] / safe, cam[..., 1] / safe
    r2 = x * x + y * y
    factor = 1 + model.k1 * r2 + model.k2 * r2 * r2
    k = model.k(w, h)
    u = np.where(ok, k[0, 0] * x * factor + k[0, 2], -1).astype(np.float32)
    v = np.where(ok, k[1, 1] * y * factor + k[1, 2], -1).astype(np.float32)
    inside = ok & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    real = cv2.remap(overlay_mask(w, h, model), u, v, cv2.INTER_NEAREST, borderValue=0) > 0
    weight = np.where(inside & real, 1.0, 0.0).astype(np.float32)
    return Warp(x0, y0, cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), weight)


def _copies(warp_: Warp, width: int, margin: int):
    """The x positions at which a warp shows on a canvas that wraps every ``width`` columns."""
    for offset in (-width, 0, width):
        x = warp_.x0 + offset
        if x < width + margin and x + warp_.image.shape[1] > -margin:
            yield x


def _seams(coarse: List[Warp], canvas: Canvas) -> Tuple[List[Any], List[Any]]:
    """Per warp: the region it wins (graph-cut seams) and its exposure gain map, at the coarse scale."""
    cv2, np = _vision()
    width = canvas.size[0]
    halo = max(w.image.shape[1] for w in coarse)
    copies = [(index, x) for index, w in enumerate(coarse) for x in _copies(w, width, halo)]
    corners = [(x, coarse[index].y0) for index, x in copies]
    masks = [cv2.UMat((coarse[index].weight > 0).astype(np.uint8) * 255) for index, _ in copies]
    exposure = cv2.detail_BlocksGainCompensator()
    block = round(GAIN_BLOCK_DEGREES * canvas.px_per_deg)
    exposure.setBlockSize(block, block)
    exposure.feed(corners, [coarse[index].image for index, _ in copies], masks)
    gains: List[Any] = [None] * len(coarse)
    for (index, x), blocks in zip(copies, exposure.getMatGains()):
        w = coarse[index]
        if gains[index] is None or 0 <= x + w.image.shape[1] / 2 < width:
            gains[index] = cv2.resize(blocks, w.image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    colors = [cv2.UMat(np.clip(coarse[index].image * gains[index][..., None], 0, 255).astype(np.float32)) for index, _ in copies]
    chosen = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD").find(colors, corners, masks)
    seams = [np.zeros(w.weight.shape, np.uint8) for w in coarse]
    for (index, x), mask in zip(copies, chosen):
        w = coarse[index]
        left, right = max(0, -x), min(w.image.shape[1], width - x)
        if left < right:
            seams[index][:, left:right] = mask.get()[:, left:right]
    return [cv2.dilate(seam, np.ones((3, 3), np.uint8)) for seam in seams], gains


def _enlarge(field: Any, coarse: Warp, fine: Warp, ratio: float, interpolation: int) -> Any:
    cv2, np = _vision()
    matrix = np.float32(
        [[ratio, 0, (fine.x0 + 0.5) * ratio - coarse.x0 - 0.5], [0, ratio, (fine.y0 + 0.5) * ratio - coarse.y0 - 0.5]]
    )
    return cv2.warpAffine(
        field, matrix, fine.image.shape[1::-1], flags=cv2.WARP_INVERSE_MAP | interpolation, borderMode=cv2.BORDER_REPLICATE
    )


def _extend_edges(w: Warp) -> Any:
    """The picture with its real colors spread over the empty border: the blender's pyramids look past
    the chosen region, and the black border or the camera's overlay must not bleed back in."""
    cv2, np = _vision()
    real = cv2.erode((w.weight > 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not real.any():
        return w.image
    _, labels = cv2.distanceTransformWithLabels((~real).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.zeros((labels.max() + 1, 3), np.uint8)
    palette[labels[real]] = w.image[real]
    return palette[labels]


def detail_of(model: CameraModel, frames: Sequence[Tuple[Any, Pose]]) -> float:
    """Pixels per degree the widest frame holds in its middle (about 24 for 1920 wide, 8 for 640)."""
    return model.f_norm * max(image.shape[1] for image, _ in frames) * math.pi / 180.0


def render(model: CameraModel, frames: Sequence[Tuple[Any, Pose]]) -> Tuple[Any, Canvas]:
    """The panorama of (image, pose) frames, cropped to the rows they cover, and its canvas: at
    PIXELS_PER_DEGREE, or less when the frames hold less detail (no point in blowing them up)."""
    cv2, np = _vision()
    full = canvas_for(model, frames, min(PIXELS_PER_DEGREE, detail_of(model, frames)))
    coarse_canvas = full.at(full.px_per_deg * SEAM_SCALE)
    coarse = [warp(model, image, pose, coarse_canvas) for image, pose in frames]
    seams, gains = _seams(coarse, coarse_canvas)
    width, height = full.size
    pad = 4 * 2**BANDS
    blender = cv2.detail_MultiBandBlender(0, BANDS)
    blender.prepare((-pad, 0, width + 2 * pad, height))
    ratio = SEAM_SCALE
    for (image, pose), small, seam_small, gain_small in zip(frames, coarse, seams, gains):
        fine = warp(model, image, pose, full)
        valid = (fine.weight > 0).astype(np.uint8) * 255
        seam = _enlarge(seam_small, small, fine, ratio, cv2.INTER_NEAREST) & valid
        gain = _enlarge(gain_small, small, fine, ratio, cv2.INTER_LINEAR)
        color = np.clip(_extend_edges(fine) * gain[..., None], 0, 255).astype(np.int16)
        for x in _copies(fine, width, pad):
            left, right = max(0, -pad - x), min(color.shape[1], width + pad - x)
            if left < right:  # contiguous copies: OpenCV 4.14's feed crashes on a strided column slice
                piece = np.ascontiguousarray(color[:, left:right])
                blender.feed(piece, np.ascontiguousarray(seam[:, left:right]), (x + left, fine.y0))
    merged, mask = blender.blend(None, None)
    image = merged[:, pad : pad + width].clip(0, 255).astype(np.uint8)
    covered = mask[:, pad : pad + width] > 0
    image[~covered] = BACKGROUND
    rows = np.where(covered.mean(axis=1) > 0.02)[0]
    if not len(rows):
        raise RuntimeError("The panorama covers nothing: no frame could be placed")
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    cropped = Canvas(full.px_per_deg, full.pitch_top - top / full.px_per_deg, (bottom - top) / full.px_per_deg)
    return image[top:bottom], cropped


def draw_places(image: Any, canvas: Canvas, places: Sequence[Dict[str, Any]]) -> Any:
    """The places' boxes and names on a copy of the panorama (yaw and pitch ranges in degrees)."""
    cv2, _ = _vision()
    out = image.copy()
    scale = max(0.5, canvas.px_per_deg / 16.0)
    for place in places:
        (y0, y1), (p0, p1) = place["yaw_range"], place["pitch_range"]
        a = canvas.point(y1, p1)
        b = canvas.point(y0, p0)
        if b[0] < a[0]:  # a box across the +-180 seam: drawn at its left end only
            b = (out.shape[1] - 1, b[1])
        color = (0, 255, 255) if place["interest"] >= 2 else (210, 210, 210)
        cv2.rectangle(out, a, b, color, max(1, round(2 * scale)))
        cv2.putText(
            out,
            place["name"],
            (a[0] + 4, max(14, a[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6 * scale,
            color,
            max(1, round(2 * scale)),
        )
    return out
