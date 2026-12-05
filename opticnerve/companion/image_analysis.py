"""On-demand measurements of preview images, never sensor or recorded-file claims."""

import threading
import time
import uuid

from ..errors import ConfigError
from ..proc import uv_sync_hint
from .tracking import tracking_box

FRAME_SECONDS = 10.0
MEASUREMENT_NOTE = (
    "Measurements describe the compressed preview, not the recorded file or sensor exposure. "
    "Luma is encoded RGB weighted with BT.709 coefficients, not linear scene luminance. "
    "Near-white/near-black pixels are preview warnings, not proof of lost recorded detail. "
    "Edge scores depend on texture, motion, processing and scale; they do not prove focus."
)


def libraries():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ConfigError(f"Preview measurements need OpenCV and NumPy: {uv_sync_hint('vision')}") from exc
    return cv2, np


def region_box(value):
    try:
        return tracking_box(value)
    except ConfigError as exc:
        raise ConfigError("Region must be [center_x, center_y, width, height] within 0..1, at least 1% per side") from exc


def measure(bgr, region=None) -> dict:
    cv2, np = libraries()
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 3:
        raise ConfigError("Preview measurement needs a nonempty 8-bit color image")
    height, width = bgr.shape[:2]
    rgb = bgr[:, :, ::-1]
    luma = np.rint(rgb @ np.array([0.2126, 0.7152, 0.0722])).astype(np.uint8)

    def distribution(values):
        percentiles = np.percentile(values, [5, 50, 95]) / 255
        return {
            "mean": round(float(values.mean()) / 255, 4),
            "p05": round(float(percentiles[0]), 4),
            "median": round(float(percentiles[1]), 4),
            "p95": round(float(percentiles[2]), 4),
            "near_black_fraction": round(float(np.mean(values <= 5)), 5),
            "near_white_fraction": round(float(np.mean(values >= 250)), 5),
        }

    def edges(values):
        if min(values.shape) < 3:
            return None
        scaled = values.astype(np.float32) / 255
        return {
            "laplacian_variance": round(float(cv2.Laplacian(scaled, cv2.CV_32F).var()), 6),
            "mean_gradient": round(
                float((np.abs(np.diff(scaled, axis=0)).mean() + np.abs(np.diff(scaled, axis=1)).mean()) / 2), 6
            ),
        }

    histograms = {"luma": np.histogram(luma, bins=64, range=(0, 256))[0].tolist()}
    for index, name in enumerate(("red", "green", "blue")):
        histograms[name] = np.histogram(rgb[:, :, index], bins=64, range=(0, 256))[0].tolist()
    result = {
        "analysis_width": width,
        "analysis_height": height,
        "histogram": {"bin_count": 64, "bin_width": 4, "range": [0, 256], "counts": histograms},
        "luma": distribution(luma),
        "edges": edges(luma),
        "grid_luma_mean": [
            [round(float(cell.mean()) / 255, 4) for cell in np.array_split(row, 3, axis=1)]
            for row in np.array_split(luma, 3, axis=0)
        ],
        "thresholds": {"near_black_max": 5, "near_white_min": 250, "code_max": 255},
        "measurement_note": MEASUREMENT_NOTE,
    }
    if region is not None:
        x, y, box_width, box_height = region_box(region)
        left, top, right, bottom = x - box_width / 2, y - box_height / 2, x + box_width / 2, y + box_height / 2
        x0, y0 = int(left * width), int(top * height)
        x1, y1 = min(width, int(np.ceil(right * width))), min(height, int(np.ceil(bottom * height)))
        selected = luma[y0:y1, x0:x1]
        mask = np.ones(luma.shape, dtype=bool)
        mask[y0:y1, x0:x1] = False
        background = luma[mask]
        result["region"] = {
            "box": list(region),
            "luma": distribution(selected),
            "edges": edges(selected),
            "background_luma": distribution(background) if background.size else None,
            "subject_minus_background_luma": round(float(selected.mean() - background.mean()) / 255, 4)
            if background.size
            else None,
            "framing": {
                "center_x": x,
                "center_y": y,
                "width_fraction": box_width,
                "height_fraction": box_height,
                "area_fraction": round(box_width * box_height, 4),
                "margins": {"left": left, "top": top, "right": 1 - right, "bottom": 1 - bottom},
            },
            "note": "The model selected this region in this exact frame; no person identification or automatic subject segmentation was performed.",
        }
    return result


class PreviewAnalysis:
    """Keep one short-lived frame so a model-selected region uses the same pixels."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._revision = 0

    def clear(self):
        with self._lock:
            self._frame = None
            self._revision += 1

    def expire(self):
        with self._lock:
            if self._frame is not None and time.monotonic() - self._frame[1] > FRAME_SECONDS:
                self._frame = None

    def run(self, args, capture, check):
        if not isinstance(args, dict) or set(args) - {"frame_id", "region"}:
            raise ConfigError("Frame analysis takes no arguments for a fresh image, or frame_id and region together")
        region = None
        if args:
            if set(args) != {"frame_id", "region"} or not isinstance(args["frame_id"], str):
                raise ConfigError("Select a region using frame_id and region from a fresh frame analysis")
            region = region_box(args["region"])
        cv2, np = libraries()
        check()
        with self._lock:
            revision, previous = self._revision, self._frame
        if region is not None:
            if previous is None or args["frame_id"] != previous[0] or time.monotonic() - previous[1] > FRAME_SECONDS:
                raise ConfigError("The analysis frame expired or was replaced; request a fresh frame")
            identity, at, pixels = previous
            result = measure(pixels, region)
            image = None
        else:
            image = capture()
            at = time.monotonic()
            check()
            pixels = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if pixels is None or min(pixels.shape[:2]) < 3 or pixels.shape[0] * pixels.shape[1] > 3840 * 2160:
                raise RuntimeError("The camera did not provide a usable preview image")
            original_height, original_width = pixels.shape[:2]
            result = measure(pixels)
            result["source_size"] = [original_width, original_height]
            result["frame_change"] = None
            if previous is not None and 0.05 <= at - previous[1] <= 3 and previous[2].shape == pixels.shape:
                difference = np.abs(pixels.astype(np.float32) - previous[2].astype(np.float32)) / 255
                result["frame_change"] = {
                    "interval_seconds": round(at - previous[1], 3),
                    "mean_absolute_rgb_change": round(float(difference.mean()), 5),
                    "note": "Change can come from subject movement, camera movement, exposure or lighting; it is not a blur diagnosis.",
                }
            identity = uuid.uuid4().hex
        check()
        with self._lock:
            if revision != self._revision:
                raise ConfigError("The camera changed during frame analysis; request a fresh frame")
            if region is None:
                self._frame = identity, at, pixels
        result.update(
            frame_id=identity,
            received_age_seconds=round(time.monotonic() - at, 3),
            source_freshness_limit_seconds=1.5,
            region_expires_in_seconds=max(0, round(FRAME_SECONDS - (time.monotonic() - at), 3)),
        )
        return result, image
