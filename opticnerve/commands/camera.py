"""Seeing and hearing: profiles, snapshots, clips, audio capture and local detection."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import Config, camera_profile_list, source_profile_list
from ..media import listen, local_mic_devices, make_pack, parse_media_source, probe, record, snapshot
from ..proc import print_json
from ..vision import detect_file, detect_local
from .common import add_audio_source_arg, add_video_source_arg, command


def cmd_camera_list(args: argparse.Namespace) -> None:
    print_json(camera_profile_list())


def cmd_source_list(args: argparse.Namespace) -> None:
    print_json(source_profile_list())


def cmd_mic_list(args: argparse.Namespace) -> None:
    print_json(local_mic_devices())


def cmd_probe(config: Config, args: argparse.Namespace) -> None:
    print_json(probe(config, args.stream))


def cmd_snapshot(config: Config, args: argparse.Namespace) -> None:
    print(snapshot(config, args.out, args.stream, args.video_source))


def cmd_look(config: Config, args: argparse.Namespace) -> None:
    image = snapshot(config, args.out, args.stream, args.video_source)
    source = parse_media_source(args.video_source or config.video_source, "video")
    print_json({"image": str(image), "stream": args.stream or config.rtsp_stream, "source": source.public_dict()})


def cmd_record(config: Config, args: argparse.Namespace) -> None:
    print(record(config, args.out, args.seconds, args.stream, args.video_source))


def cmd_listen(config: Config, args: argparse.Namespace) -> None:
    print(listen(config, args.out, args.seconds, args.stream, args.audio_source))


def cmd_pack(config: Config, args: argparse.Namespace) -> None:
    print(make_pack(config, args.seconds, args.stream))


def cmd_detect(config: Config, args: argparse.Namespace) -> None:
    print_json(
        detect_local(
            config,
            args.mode,
            args.seconds,
            args.stream,
            args.video_source,
            args.sample_interval,
            args.width,
            args.motion_threshold,
            args.min_area,
            args.out,
        )
    )


def cmd_detect_file(args: argparse.Namespace) -> None:
    print_json(
        detect_file(
            args.input_file,
            args.mode,
            args.sample_interval,
            args.width,
            args.motion_threshold,
            args.min_area,
            args.out,
        )
    )


def add_detection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=["motion", "person", "face", "all"], default="all")
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--motion-threshold", type=int, default=25)
    parser.add_argument("--min-area", type=int, default=700)
    parser.add_argument("--out", default=None, help="Optional annotated JPEG path for the last detection.")


def register(sub: Any) -> None:
    command(sub, "camera-list", "List camera profiles from cameras.json in the bridge home.", cmd_camera_list, needs_config=False)
    command(
        sub,
        "source-list",
        "List media source profiles from sources.json in the bridge home.",
        cmd_source_list,
        needs_config=False,
    )
    command(sub, "mic-list", "List local microphones usable as --audio-source mic:<device>.", cmd_mic_list, needs_config=False)

    probe_p = command(sub, "probe", "Print ffprobe JSON for the camera RTSP stream.", cmd_probe)
    probe_p.add_argument("--stream", default=None, help="RTSP stream name, e.g. stream1 or stream2.")

    snapshot_p = command(sub, "snapshot", "Capture one JPEG frame and print its path.", cmd_snapshot)
    snapshot_p.add_argument("--out", default=None)
    snapshot_p.add_argument("--stream", default=None)
    add_video_source_arg(snapshot_p)

    look_p = command(sub, "look", "Capture one JPEG and return machine-friendly JSON (for agents).", cmd_look)
    look_p.add_argument("--out", default=None)
    look_p.add_argument("--stream", default=None)
    add_video_source_arg(look_p)

    record_p = command(sub, "record", "Record a short MP4 clip.", cmd_record)
    record_p.add_argument("--out", default=None)
    record_p.add_argument("--seconds", type=float, default=15)
    record_p.add_argument("--stream", default=None)
    add_video_source_arg(record_p)

    listen_p = command(sub, "listen", "Record an audio source to a 16 kHz mono WAV.", cmd_listen)
    listen_p.add_argument("--out", default=None)
    listen_p.add_argument("--seconds", type=float, default=10)
    listen_p.add_argument("--stream", default=None)
    add_audio_source_arg(listen_p)

    pack_p = command(sub, "pack", "Capture a snapshot, a clip, audio and a manifest.", cmd_pack)
    pack_p.add_argument("--seconds", type=float, default=8)
    pack_p.add_argument("--stream", default=None)

    detect_p = command(sub, "detect", "Local OpenCV motion/person/face detection over a video source.", cmd_detect)
    detect_p.add_argument("--seconds", type=float, default=6)
    detect_p.add_argument("--stream", default=None)
    add_video_source_arg(detect_p)
    add_detection_args(detect_p)

    detect_file_p = command(
        sub, "detect-file", "Run local detection on an image or video file.", cmd_detect_file, needs_config=False
    )
    detect_file_p.add_argument("input_file")
    add_detection_args(detect_file_p)
