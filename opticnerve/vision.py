from __future__ import annotations

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from . import paths
from .config import Config
from .errors import ConfigError
from .media import base_ffmpeg_command_for_source, parse_media_source
from .proc import DEFAULT_COMMAND_TIMEOUT_SECONDS, run_checked, uv_sync_hint

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(f"Missing OpenCV. Install the optional extra: {uv_sync_hint('vision')}") from exc
    return cv2


# cv2.imread and cv2.imwrite cannot open paths with non-ASCII characters on Windows
# (C:\Users\José\...), so images are read and written by Python and coded in memory.


def read_image(path: Path) -> Any:
    """Decode an image file (BGR); RuntimeError naming the file when it cannot be read."""
    cv2 = require_cv2()
    import numpy as np  # OpenCV depends on numpy.

    try:
        data = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Could not read image file {path}: {exc.strerror or exc}") from exc
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise RuntimeError(f"Could not decode image file: {path}")
    return image


def write_image(path: Path, image: Any) -> None:
    """Encode ``image`` in memory by the file extension and write the bytes."""
    cv2 = require_cv2()
    try:
        ok, encoded = cv2.imencode(path.suffix, image)
    except cv2.error as exc:
        raise RuntimeError(f"Could not encode the image as {path.suffix or '(no extension)'}: {path}") from exc
    if not ok:
        raise RuntimeError(f"Could not encode the image as {path.suffix}: {path}")
    path.write_bytes(encoded.tobytes())


@contextmanager
def temporary_frame_dir(prefix: str) -> Iterator[Path]:
    """A folder for extracted frames under <home>/runtime, removed however the command ends (Ctrl-C too)."""
    frame_dir = Path(tempfile.mkdtemp(dir=paths.runtime_dir(), prefix=prefix))
    try:
        yield frame_dir
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)


def resized_frame(cv2, frame: Any, width: int) -> Any:
    height, current_width = frame.shape[:2]
    if current_width <= width:
        return frame
    ratio = width / float(current_width)
    return cv2.resize(frame, (width, int(height * ratio)))


def rects_to_boxes(rects: Any) -> List[Dict[str, int]]:
    boxes: List[Dict[str, int]] = []
    for rect in rects:
        x, y, width, height = [int(value) for value in rect]
        boxes.append({"x": x, "y": y, "width": width, "height": height})
    return boxes


def draw_boxes(cv2, frame: Any, boxes: List[Dict[str, int]], label: str, color: tuple[int, int, int]) -> None:
    for box in boxes:
        x = box["x"]
        y = box["y"]
        width = box["width"]
        height = box["height"]
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        cv2.putText(frame, label, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def prepare_detectors(cv2, mode: str) -> tuple[bool, Any, Any]:
    wants_motion = mode in ("motion", "all")
    hog = None
    if mode in ("person", "all"):
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    face_cascade = None
    if mode in ("face", "all"):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if face_cascade.empty():
            raise RuntimeError("Could not load OpenCV Haar face cascade")
    return wants_motion, hog, face_cascade


def analyze_detection_frames(
    cv2,
    frame_paths: List[Path],
    mode: str,
    sample_interval: float,
    motion_threshold: int,
    min_area: int,
    out: Optional[str],
    output_context: Dict[str, Any],
) -> Dict[str, Any]:
    wants_motion, hog, face_cascade = prepare_detectors(cv2, mode)
    wants_person = hog is not None
    wants_face = face_cascade is not None
    fps = max(0.1, min(10.0, 1.0 / sample_interval))
    previous_gray = None
    processed = 0
    detections: List[Dict[str, Any]] = []
    counts = {"motion_frames": 0, "person_frames": 0, "face_frames": 0}
    max_motion_area = 0
    annotated = None
    for frame_path in frame_paths:
        frame = read_image(frame_path)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)
        event: Dict[str, Any] = {"offset_seconds": round(processed / fps, 3), "frame": frame_path.name}
        event_detected = False
        motion_boxes: List[Dict[str, int]] = []
        if wants_motion and previous_gray is not None:
            delta = cv2.absdiff(previous_gray, gray_blur)
            thresh = cv2.threshold(delta, motion_threshold, 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rects = []
            for contour in contours:
                area = int(cv2.contourArea(contour))
                if area < min_area:
                    continue
                max_motion_area = max(max_motion_area, area)
                rects.append(cv2.boundingRect(contour))
            motion_boxes = rects_to_boxes(rects)
            if motion_boxes:
                counts["motion_frames"] += 1
                event_detected = True
            event["motion"] = {"detected": bool(motion_boxes), "boxes": motion_boxes}
        previous_gray = gray_blur

        person_boxes: List[Dict[str, int]] = []
        if wants_person and hog is not None:
            rects, weights = hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
            person_boxes = rects_to_boxes(rects)
            if person_boxes:
                counts["person_frames"] += 1
                event_detected = True
            event["person"] = {
                "detected": bool(person_boxes),
                "boxes": person_boxes,
                "weights": [round(float(weight), 4) for weight in weights],
            }

        face_boxes: List[Dict[str, int]] = []
        if wants_face and face_cascade is not None:
            rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            face_boxes = rects_to_boxes(rects)
            if face_boxes:
                counts["face_frames"] += 1
                event_detected = True
            event["face"] = {"detected": bool(face_boxes), "boxes": face_boxes}

        if event_detected:
            annotated = frame.copy()
            draw_boxes(cv2, annotated, motion_boxes, "motion", (0, 200, 255))
            draw_boxes(cv2, annotated, person_boxes, "person", (0, 255, 0))
            draw_boxes(cv2, annotated, face_boxes, "face", (255, 0, 0))
            detections.append(event)
        processed += 1

    output_path = None
    if out and annotated is not None:
        output = paths.resolve_cwd_path(out)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_image(output, annotated)
        output_path = str(output)

    result = {
        "mode": mode,
        "sample_interval": sample_interval,
        "frames_processed": processed,
        "detected": bool(detections),
        "counts": counts,
        "max_motion_area": max_motion_area,
        "events": detections,
        "annotated_image": output_path,
        "note": "Person and face detection are class-level only; no identity recognition is performed.",
    }
    result.update(output_context)
    return result


def capture_detection_frames(
    config: Config,
    frame_dir: Path,
    seconds: float,
    stream: Optional[str],
    sample_interval: float,
    width: int,
    video_source: Optional[str] = None,
) -> List[Path]:
    fps = max(0.1, min(10.0, 1.0 / sample_interval))
    frame_pattern = frame_dir / "frame-%04d.jpg"
    source = parse_media_source(video_source or config.video_source, "video")
    ffmpeg_cmd = base_ffmpeg_command_for_source(config, source, stream) + [
        "-y",
        "-t",
        str(seconds),
        "-vf",
        f"fps={fps},scale={width}:-2",
        "-q:v",
        "2",
        str(frame_pattern),
    ]
    run_checked(ffmpeg_cmd, timeout=max(DEFAULT_COMMAND_TIMEOUT_SECONDS, seconds + 20))
    frame_paths = sorted(frame_dir.glob("frame-*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"No frames captured from source: {source.public_dict()}")
    return frame_paths


def extract_file_detection_frames(
    cv2,
    frame_dir: Path,
    input_path: Path,
    sample_interval: float,
    width: int,
) -> List[Path]:
    if not input_path.exists():
        raise RuntimeError(f"Input file does not exist: {input_path}")
    if input_path.suffix.lower() in IMAGE_SUFFIXES:
        frame = resized_frame(cv2, read_image(input_path), width)
        frame_path = frame_dir / "frame-0001.jpg"
        write_image(frame_path, frame)
        return [frame_path]
    fps = max(0.1, min(10.0, 1.0 / sample_interval))
    frame_pattern = frame_dir / "frame-%04d.jpg"
    ffmpeg_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-y",
        "-vf",
        f"fps={fps},scale={width}:-2",
        "-q:v",
        "2",
        str(frame_pattern),
    ]
    run_checked(ffmpeg_cmd, timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS)
    frame_paths = sorted(frame_dir.glob("frame-*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"No frames extracted from input file: {input_path}")
    return frame_paths


def validate_detect_args(mode: str, sample_interval: float, width: int) -> None:
    if mode not in ("motion", "person", "face", "all"):
        raise ConfigError("--mode must be motion, person, face, or all")
    if sample_interval <= 0:
        raise ConfigError("--sample-interval must be positive")
    if width < 120:
        raise ConfigError("--width must be at least 120")


def detect_local(
    config: Config,
    mode: str,
    seconds: float,
    stream: Optional[str],
    video_source: Optional[str],
    sample_interval: float,
    width: int,
    motion_threshold: int,
    min_area: int,
    out: Optional[str],
) -> Dict[str, Any]:
    validate_detect_args(mode, sample_interval, width)
    if seconds <= 0:
        raise ConfigError("--seconds must be positive")
    cv2 = require_cv2()
    source = parse_media_source(video_source or config.video_source, "video")
    with temporary_frame_dir("detect-frames-") as frame_dir:
        if source.kind in {"file", "loop-file"} and Path(source.value).suffix.lower() in IMAGE_SUFFIXES:
            frame_paths = extract_file_detection_frames(cv2, frame_dir, Path(source.value), sample_interval, width)
        else:
            frame_paths = capture_detection_frames(config, frame_dir, seconds, stream, sample_interval, width, video_source)
        return analyze_detection_frames(
            cv2,
            frame_paths,
            mode,
            sample_interval,
            motion_threshold,
            min_area,
            out,
            {
                "camera_profile": config.camera_profile or None,
                "camera_host": config.host,
                "stream": stream or config.rtsp_stream,
                "seconds": seconds,
                "source": source.public_dict(),
            },
        )


def detect_file(
    input_file: str,
    mode: str,
    sample_interval: float,
    width: int,
    motion_threshold: int,
    min_area: int,
    out: Optional[str],
) -> Dict[str, Any]:
    validate_detect_args(mode, sample_interval, width)
    cv2 = require_cv2()
    input_path = paths.resolve_cwd_path(input_file)
    with temporary_frame_dir("detect-file-frames-") as frame_dir:
        frame_paths = extract_file_detection_frames(cv2, frame_dir, input_path, sample_interval, width)
        return analyze_detection_frames(
            cv2,
            frame_paths,
            mode,
            sample_interval,
            motion_threshold,
            min_area,
            out,
            {"source": "file", "input": str(input_path)},
        )
