"""Pictures from the sensor stream the body already reads: instant, no camera request of their own.

The Tapo sensor stream shows the room late: a head move appears in its frames about 1.7 s
after it happens and its last frames still move up to 2.1 s after the head settled
(measured 2026-11-19 on a C210 over Wi-Fi, also with ffmpeg's -max_delay 0). A frame that
must show where the head points now is therefore taken STREAM_LAG_SECONDS after it stopped.

"After it stopped" cannot come from the camera alone: the C210 reports the commanded position
over ONVIF, not the real one, so a look_at returns while the head still turns, and a long turn
outlasts the lag (frames up to 16 degrees off, measured 2026-11-20). So the picture must also be
still: the global shift between consecutive frames (phase correlation, which a person walking
by hardly moves) stays under STILL_SHIFT_PIXELS for STILL_PAIRS pairs in a row.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Tuple

STREAM_LAG_SECONDS = 2.0
JPEG_QUALITY = 85
FRESH_TIMEOUT_SECONDS = 20.0
POLL_SECONDS = 0.05
# Still picture: frames compared at this width; a shift under STILL_SHIFT_PIXELS (at that width)
# for STILL_PAIRS consecutive pairs. Below STILL_MIN_RESPONSE the correlation has nothing to hold on
# to (a blank wall, darkness): such a pair counts as still, as there is nothing in it to misplace.
STILL_WIDTH = 320
STILL_SHIFT_PIXELS = 0.75
STILL_PAIRS = 2
STILL_MIN_RESPONSE = 0.05


def jpeg(frame: Any, quality: int = JPEG_QUALITY) -> bytes:
    from .senses import require_vision

    cv2, _ = require_vision()
    ok, data = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Could not encode the camera frame as JPEG")
    return data.tobytes()


def fresh_frame(
    body: Any,
    *,
    lag: float = STREAM_LAG_SECONDS,
    timeout: float = FRESH_TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Tuple[float, Any]:
    """(arrival time, frame) of the first frame that shows the room with the head standing where it is
    now: the stream lag after the reported stop, then a still picture."""
    deadline = clock() + timeout
    frames = body.frames()

    def next_frame(counter: int) -> Tuple[int, float, Any]:
        remaining = deadline - clock()
        if remaining <= 0.0:
            raise TimeoutError(f"No still camera picture within {timeout:g}s (the head or the picture kept moving)")
        # The whole remaining time: a stream that just opened takes a few seconds to its first frame.
        return frames.wait_for_new(counter, timeout=remaining)

    while True:
        while body.moving():
            if clock() >= deadline:
                raise TimeoutError(f"The head kept moving for {timeout:g}s; no still picture")
            sleep(POLL_SECONDS)
        ready_at = clock() + max(0.0, lag - body.seconds_since_motion())
        counter, ts, frame = 0, 0.0, None
        while ts < ready_at:
            counter, ts, frame = next_frame(counter)
        if body.moving() or body.seconds_since_motion() < lag - (clock() - ts):
            continue
        still = 0
        while still < STILL_PAIRS and not body.moving():
            previous = frame
            counter, ts, frame = next_frame(counter)
            still = still + 1 if frame_shift(previous, frame) <= STILL_SHIFT_PIXELS else 0
        if still >= STILL_PAIRS:
            return ts, frame


def frame_shift(a: Any, b: Any) -> float:
    """How far the whole picture moved between two frames, in pixels at STILL_WIDTH (0 when the
    frames hold nothing to compare)."""
    from .senses import require_vision

    cv2, np = require_vision()

    def gray(frame: Any) -> Any:
        image = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height = max(1, round(image.shape[0] * STILL_WIDTH / image.shape[1]))
        return cv2.resize(image, (STILL_WIDTH, height), interpolation=cv2.INTER_AREA).astype(np.float32)

    first, second = gray(a), gray(b)
    window = cv2.createHanningWindow((first.shape[1], first.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(first, second, window)
    return 0.0 if response < STILL_MIN_RESPONSE else math.hypot(dx, dy)


def fresh_picture(body: Any, *, lag: float = STREAM_LAG_SECONDS, timeout: float = FRESH_TIMEOUT_SECONDS) -> bytes:
    """A JPEG of the room as it is now, from the stream the body already reads."""
    return jpeg(fresh_frame(body, lag=lag, timeout=timeout)[1])
