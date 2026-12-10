"""A synthetic room for the panorama tests: a textured world seen through the camera model at known poses."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

from opticnerve.mind.camera_model import C210, CameraModel, Pose, directions

# The world texture: yaw +180 at the left edge to -180 at the right, pitch +60 at the top to -60 at the bottom.
WORLD_PPD = 8.0
WORLD_TOP = 60.0


@lru_cache(maxsize=2)
def world(seed: int = 7) -> np.ndarray:
    """Random shapes over a gray wall: corners everywhere for the feature matcher."""
    import cv2

    rng = np.random.default_rng(seed)
    width, height = round(360 * WORLD_PPD), round(2 * WORLD_TOP * WORLD_PPD)
    image = np.full((height, width, 3), 120, np.uint8)
    for _ in range(2500):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        size = int(rng.integers(3, 25))
        if rng.random() < 0.5:
            cv2.circle(image, (x, y), size, color, -1)
        else:
            cv2.rectangle(image, (x, y), (x + size, y + int(rng.integers(3, 25))), color, -1)
    return image


def world_pixels(yaw: np.ndarray, pitch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return ((180.0 - yaw) % 360.0) * WORLD_PPD, (WORLD_TOP - pitch) * WORLD_PPD


def world_color(yaw: float, pitch: float) -> np.ndarray:
    import cv2

    x, y = world_pixels(np.float32([[yaw]]), np.float32([[pitch]]))
    return cv2.remap(world(), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[0, 0]


@lru_cache(maxsize=64)
def view(pose: Pose, width: int = 640, height: int = 360, model: CameraModel = C210) -> np.ndarray:
    """What the camera sees at ``pose``: the world through the lens."""
    import cv2

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays = model.rays(np.stack([us.ravel(), vs.ravel()], 1), width, height)
    found = directions(rays @ pose.rotation().T)
    x, y = world_pixels(found[:, 0], found[:, 1])
    maps = x.reshape(height, width).astype(np.float32), y.reshape(height, width).astype(np.float32)
    image = cv2.remap(world(), maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    image.flags.writeable = False
    return image


def pixel_of(pose: Pose, yaw: float, pitch: float, width: int, height: int, model: CameraModel = C210) -> Tuple[float, float]:
    """Where a world direction shows in a frame at ``pose`` (pixels)."""
    from opticnerve.mind.panorama import direction_vector

    cam = np.array([direction_vector(yaw, pitch)]) @ pose.rotation()
    u, v = model.project(cam, width, height)[0]
    return float(u), float(v)


def box_around(pose: Pose, yaw: float, pitch: float, half: Tuple[float, float], width: int = 640, height: int = 360) -> list:
    """The box (ymin, xmin, ymax, xmax; 0..1) a thing ``half`` (yaw, pitch) degrees wide around (yaw, pitch)
    takes in a frame at ``pose``."""
    corners = [pixel_of(pose, yaw + dy, pitch + dp, width, height) for dy in (-half[0], half[0]) for dp in (-half[1], half[1])]
    xs = [u / width for u, _ in corners]
    ys = [v / height for _, v in corners]
    return [max(0.0, min(ys)), max(0.0, min(xs)), min(1.0, max(ys)), min(1.0, max(xs))]
