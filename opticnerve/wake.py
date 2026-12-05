from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import wave
from array import array
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from . import paths
from .config import Config
from .errors import ConfigError
from .proc import DEFAULT_COMMAND_TIMEOUT_SECONDS, audio_duration_seconds, run_checked, uv_sync_hint
from .voice import elevenlabs_tts

OPENWAKEWORD_FRAME_SAMPLES = 1280  # 80 ms at 16 kHz, per openWakeWord docs.


WAKE_MAX_REPORTED_DETECTIONS = 20


def wake_sample_text_variants(phrase: str, count: int) -> List[str]:
    cleaned = phrase.strip()
    if not cleaned:
        raise ConfigError("--phrase must be non-empty")
    base = [
        cleaned,
        f"{cleaned}.",
        f"{cleaned}...",
    ]
    return [base[index % len(base)] for index in range(count)]


def wake_augmentation_plan(count: int) -> List[Dict[str, str]]:
    variants = [
        {"name": "clean", "filter": "anull"},
        {"name": "quiet", "filter": "volume=0.72"},
        {"name": "louder", "filter": "volume=1.18"},
        {"name": "slower", "filter": "atempo=0.94,volume=0.95"},
        {"name": "faster", "filter": "atempo=1.06,volume=1.0"},
        {"name": "room", "filter": "aecho=0.8:0.88:60:0.12"},
    ]
    return [variants[index % len(variants)] for index in range(count)]


def convert_to_wake_wav(input_audio: Path, output_wav: Path, audio_filter: str) -> None:
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_audio),
        "-y",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-af",
        audio_filter,
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    run_checked(cmd, timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS)


def wake_dataset_slug(phrase: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", phrase.strip().lower()).strip("-") or "wake-word"


def build_wake_samples(
    config: Config,
    phrase: str,
    count: int,
    tts_count: int,
    voice: str,
    out_dir: Optional[str],
    dry_run: bool,
) -> Dict[str, Any]:
    if count < 1:
        raise ConfigError("--count must be at least 1")
    if tts_count < 1:
        raise ConfigError("--tts-count must be at least 1")
    selected_tts_count = min(count, tts_count)
    output_dir = paths.resolve_cwd_path(out_dir) if out_dir else paths.home() / "datasets" / "wake" / wake_dataset_slug(phrase)
    texts = wake_sample_text_variants(phrase, selected_tts_count)
    augmentations = wake_augmentation_plan(count)
    plan: List[Dict[str, Any]] = []
    base_mp3_paths: Dict[int, Path] = {}
    for index in range(count):
        base_index = index % selected_tts_count
        aug = augmentations[index]
        base_key = f"{voice}\0{texts[base_index]}".encode("utf-8")
        base_hash = hashlib.sha1(base_key).hexdigest()[:12]
        base_mp3_path = output_dir / "base" / f"base-{base_index:03d}-{base_hash}.mp3"
        base_mp3_paths[base_index] = base_mp3_path
        plan.append(
            {
                "index": index,
                "base_index": base_index,
                "base_hash": base_hash,
                "text": texts[base_index],
                "voice": voice,
                "augmentation": aug["name"],
                "filter": aug["filter"],
                "mp3": str(base_mp3_path),
                "wav": str(output_dir / "wav" / f"{index:04d}-{aug['name']}.wav"),
            }
        )
    if dry_run:
        return {
            "dry_run": True,
            "phrase": phrase,
            "voice": voice,
            "count": count,
            "tts_count": selected_tts_count,
            "out_dir": str(output_dir),
            "plan": plan,
        }

    config.require_elevenlabs()
    (output_dir / "base").mkdir(parents=True, exist_ok=True)
    (output_dir / "wav").mkdir(parents=True, exist_ok=True)
    base_mp3s: Dict[int, Path] = {}
    for base_index, text in enumerate(texts):
        mp3_path = base_mp3_paths[base_index]
        if not mp3_path.exists():
            elevenlabs_tts(config, text, str(mp3_path), voice)
        base_mp3s[base_index] = mp3_path

    samples: List[Dict[str, Any]] = []
    for item in plan:
        wav_path = Path(item["wav"])
        convert_to_wake_wav(base_mp3s[int(item["base_index"])], wav_path, str(item["filter"]))
        sample = dict(item)
        sample["duration_seconds"] = audio_duration_seconds(str(wav_path))
        samples.append(sample)

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "phrase": phrase,
        "voice": voice,
        "count": count,
        "tts_count": selected_tts_count,
        "format": "16-bit PCM WAV, mono, 16 kHz",
        "samples": samples,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"manifest": str(manifest_path), "out_dir": str(output_dir), "samples": samples}


@dataclass(frozen=True)
class WakeOptions:
    engine: str
    model_path: str
    threshold: float
    inference_framework: str
    vad_threshold: float
    speex: bool
    picovoice_access_key: str
    porcupine_keyword_path: str
    porcupine_keyword: str
    porcupine_model_path: str
    porcupine_sensitivity: float

    def public_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "model_path": self.model_path or None,
            "threshold": self.threshold,
            "inference_framework": self.inference_framework,
            "vad_threshold": self.vad_threshold,
            "speex": self.speex,
            "picovoice_access_key": "***" if self.picovoice_access_key else None,
            "porcupine_keyword_path": self.porcupine_keyword_path or None,
            "porcupine_keyword": self.porcupine_keyword or None,
            "porcupine_model_path": self.porcupine_model_path or None,
            "porcupine_sensitivity": self.porcupine_sensitivity,
        }


def normalize_wake_engine(engine: str) -> str:
    selected = (engine or "off").strip().lower()
    aliases = {"none": "off", "disabled": "off", "false": "off", "0": "off"}
    selected = aliases.get(selected, selected)
    if selected not in {"off", "openwakeword", "porcupine"}:
        raise ConfigError("Wake engine must be one of: off, openwakeword, porcupine")
    return selected


def resolve_model_reference(value: str, resolve_path: Callable[[str], Path]) -> str:
    selected = (value or "").strip()
    if not selected:
        return ""
    looks_like_path = (
        "/" in selected
        or "\\" in selected
        or selected.startswith(".")
        or selected.startswith("~")
        or Path(selected).suffix.lower() in {".onnx", ".tflite", ".ppn", ".pv", ".pkl"}
    )
    if looks_like_path:
        return str(resolve_path(selected))
    return selected


def cli_or_config_path(arg_value: Optional[str], config_value: str) -> str:
    """CLI paths resolve against the current directory; .env paths against the bridge home."""
    if arg_value:
        return resolve_model_reference(arg_value, paths.resolve_cwd_path)
    return resolve_model_reference(config_value, paths.resolve_home_path)


def resolve_wake_options(
    config: Config,
    args: argparse.Namespace,
    default_engine: str = "off",
) -> WakeOptions:
    arg_engine = getattr(args, "wake_engine", None)
    selected_engine = normalize_wake_engine(arg_engine or config.wake_engine or default_engine)
    if selected_engine == "off" and default_engine != "off" and not arg_engine and config.wake_engine == "off":
        selected_engine = normalize_wake_engine(default_engine)

    arg_speex = getattr(args, "wake_speex", None)
    wake_threshold = getattr(args, "wake_threshold", None)
    wake_vad_threshold = getattr(args, "wake_vad_threshold", None)
    porcupine_sensitivity = getattr(args, "porcupine_sensitivity", None)
    return WakeOptions(
        engine=selected_engine,
        model_path=cli_or_config_path(getattr(args, "wake_model", None), config.wake_model_path),
        threshold=float(config.wake_threshold if wake_threshold is None else wake_threshold),
        inference_framework=(getattr(args, "wake_inference_framework", None) or config.wake_inference_framework).lower(),
        vad_threshold=float(config.wake_vad_threshold if wake_vad_threshold is None else wake_vad_threshold),
        speex=config.wake_speex if arg_speex is None else bool(arg_speex),
        picovoice_access_key=(getattr(args, "picovoice_access_key", None) or config.picovoice_access_key),
        porcupine_keyword_path=cli_or_config_path(getattr(args, "porcupine_keyword_path", None), config.porcupine_keyword_path),
        porcupine_keyword=(getattr(args, "porcupine_keyword", None) or config.porcupine_keyword),
        porcupine_model_path=cli_or_config_path(getattr(args, "porcupine_model_path", None), config.porcupine_model_path),
        porcupine_sensitivity=float(config.porcupine_sensitivity if porcupine_sensitivity is None else porcupine_sensitivity),
    )


def read_pcm16_wav(wav_path: Path) -> tuple[array, int, float]:
    with wave.open(str(wav_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)
    if sample_width != 2:
        raise RuntimeError(f"Wake-word detection expects 16-bit PCM WAV, got sample width {sample_width}")
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if channels > 1:
        samples = array("h", (samples[i] for i in range(0, len(samples), channels)))
    duration = frame_count / sample_rate if sample_rate else 0.0
    return samples, sample_rate, duration


def iter_audio_frames(samples: array, frame_samples: int, pad_final: bool = False) -> Iterable[array]:
    for offset in range(0, len(samples), frame_samples):
        frame = samples[offset : offset + frame_samples]
        if len(frame) < frame_samples:
            if not pad_final:
                break
            frame = array("h", frame)
            frame.extend([0] * (frame_samples - len(frame)))
        yield frame


class WakeDetector:
    engine = "base"

    def detect_path(self, wav_path: Path) -> Dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class OpenWakeWordDetector(WakeDetector):
    engine = "openwakeword"

    def __init__(self, options: WakeOptions):
        if not options.model_path:
            raise ConfigError("openWakeWord needs --wake-model or OPTICNERVE_WAKE_MODEL_PATH")
        model_ref = Path(options.model_path)
        if model_ref.suffix.lower() in {".onnx", ".tflite"} and not model_ref.exists():
            raise ConfigError(f"openWakeWord model does not exist: {model_ref}")
        if not 0.0 <= options.threshold <= 1.0:
            raise ConfigError("--wake-threshold must be between 0 and 1")
        if not 0.0 <= options.vad_threshold <= 1.0:
            raise ConfigError("--wake-vad-threshold must be between 0 and 1")
        if options.inference_framework not in {"onnx", "tflite"}:
            raise ConfigError("--wake-inference-framework must be onnx or tflite")
        try:
            import numpy as np
            from openwakeword.model import Model
        except ImportError as exc:
            raise ConfigError(f"Missing openWakeWord dependency. Install the optional extra: {uv_sync_hint('wake')}") from exc

        self.np = np
        self.options = options
        try:
            self.model = Model(
                wakeword_models=[options.model_path],
                inference_framework=options.inference_framework,
                vad_threshold=options.vad_threshold,
                enable_speex_noise_suppression=options.speex,
            )
        except Exception as exc:
            raise ConfigError(f"Could not initialize openWakeWord model: {exc}") from exc

    def detect_path(self, wav_path: Path) -> Dict[str, Any]:
        samples, sample_rate, duration = read_pcm16_wav(wav_path)
        if sample_rate != 16000:
            raise RuntimeError(f"openWakeWord expects 16 kHz WAV; got {sample_rate} Hz")
        self.model.reset()

        # Pad the clip like openWakeWord's predict_clip() helper, so short files and
        # model warmup frames behave the same as the upstream streaming simulation.
        padded = array("h", [0] * 16000)
        padded.extend(samples)
        padded.extend([0] * 16000)

        max_label: Optional[str] = None
        max_score = 0.0
        detections: List[Dict[str, Any]] = []
        for frame_index, frame in enumerate(iter_audio_frames(padded, OPENWAKEWORD_FRAME_SAMPLES)):
            prediction = self.model.predict(self.np.array(frame, dtype=self.np.int16))
            seconds = max(0.0, (frame_index * OPENWAKEWORD_FRAME_SAMPLES / 16000.0) - 1.0)
            for label, raw_score in prediction.items():
                score = float(raw_score)
                if score > max_score:
                    max_score = score
                    max_label = str(label)
                if score >= self.options.threshold:
                    detections.append(
                        {
                            "label": str(label),
                            "score": round(score, 6),
                            "seconds": round(seconds, 3),
                        }
                    )

        return {
            "engine": self.engine,
            "audio": str(wav_path),
            "sample_rate": sample_rate,
            "duration_seconds": round(duration, 3),
            "frame_samples": OPENWAKEWORD_FRAME_SAMPLES,
            "threshold": self.options.threshold,
            "model": self.options.model_path,
            "detected": bool(detections),
            "max_label": max_label,
            "max_score": round(max_score, 6),
            "detection_count": len(detections),
            "detections": detections[:WAKE_MAX_REPORTED_DETECTIONS],
        }


class PorcupineWakeDetector(WakeDetector):
    engine = "porcupine"

    def __init__(self, options: WakeOptions):
        if not options.picovoice_access_key:
            raise ConfigError("Porcupine needs --picovoice-access-key or PICOVOICE_ACCESS_KEY")
        if not options.porcupine_keyword_path and not options.porcupine_keyword:
            raise ConfigError("Porcupine needs --porcupine-keyword-path/OPTICNERVE_PORCUPINE_KEYWORD_PATH or --porcupine-keyword")
        if options.porcupine_keyword_path and not Path(options.porcupine_keyword_path).exists():
            raise ConfigError(f"Porcupine keyword file does not exist: {options.porcupine_keyword_path}")
        if options.porcupine_model_path and not Path(options.porcupine_model_path).exists():
            raise ConfigError(f"Porcupine model file does not exist: {options.porcupine_model_path}")
        if not 0.0 <= options.porcupine_sensitivity <= 1.0:
            raise ConfigError("--porcupine-sensitivity must be between 0 and 1")
        try:
            import pvporcupine
        except ImportError as exc:
            raise ConfigError(f"Missing Porcupine dependency. Install the optional extra: {uv_sync_hint('wake')}") from exc

        self.options = options
        self.keyword_labels: List[str] = []
        kwargs: Dict[str, Any] = {"access_key": options.picovoice_access_key}
        if options.porcupine_keyword_path:
            kwargs["keyword_paths"] = [options.porcupine_keyword_path]
            self.keyword_labels = [Path(options.porcupine_keyword_path).stem]
        else:
            kwargs["keywords"] = [options.porcupine_keyword]
            self.keyword_labels = [options.porcupine_keyword]
        kwargs["sensitivities"] = [options.porcupine_sensitivity] * len(self.keyword_labels)
        if options.porcupine_model_path:
            kwargs["model_path"] = options.porcupine_model_path
        try:
            self.handle = pvporcupine.create(**kwargs)
        except Exception as exc:
            raise ConfigError(f"Could not initialize Porcupine: {exc}") from exc

    def detect_path(self, wav_path: Path) -> Dict[str, Any]:
        samples, sample_rate, duration = read_pcm16_wav(wav_path)
        if sample_rate != self.handle.sample_rate:
            raise RuntimeError(f"Porcupine expects {self.handle.sample_rate} Hz WAV; got {sample_rate} Hz")
        detections: List[Dict[str, Any]] = []
        for frame_index, frame in enumerate(iter_audio_frames(samples, self.handle.frame_length, pad_final=True)):
            keyword_index = int(self.handle.process(list(frame)))
            if keyword_index >= 0:
                label = self.keyword_labels[keyword_index] if keyword_index < len(self.keyword_labels) else str(keyword_index)
                detections.append(
                    {
                        "label": label,
                        "keyword_index": keyword_index,
                        "seconds": round(frame_index * self.handle.frame_length / sample_rate, 3),
                    }
                )
        return {
            "engine": self.engine,
            "audio": str(wav_path),
            "sample_rate": sample_rate,
            "duration_seconds": round(duration, 3),
            "frame_samples": self.handle.frame_length,
            "sensitivity": self.options.porcupine_sensitivity,
            "model": self.options.porcupine_model_path or None,
            "keyword_path": self.options.porcupine_keyword_path or None,
            "keyword": self.options.porcupine_keyword or None,
            "detected": bool(detections),
            "detection_count": len(detections),
            "detections": detections[:WAKE_MAX_REPORTED_DETECTIONS],
        }

    def close(self) -> None:
        self.handle.delete()


def create_wake_detector(options: WakeOptions) -> Optional[WakeDetector]:
    if options.engine == "off":
        return None
    if options.engine == "openwakeword":
        return OpenWakeWordDetector(options)
    if options.engine == "porcupine":
        return PorcupineWakeDetector(options)
    raise ConfigError(f"Unsupported wake engine: {options.engine}")


def wake_check(audio_file: str, options: WakeOptions) -> Dict[str, Any]:
    if options.engine == "off":
        raise ConfigError("wake-check needs --wake-engine openwakeword or porcupine")
    path = paths.resolve_cwd_path(audio_file)
    if not path.exists():
        raise RuntimeError(f"Audio file does not exist: {path}")
    detector = create_wake_detector(options)
    if detector is None:
        raise ConfigError("wake-check needs an enabled wake engine")
    try:
        return detector.detect_path(path)
    finally:
        detector.close()
