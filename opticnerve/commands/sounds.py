"""Procedural pet sounds and creature babble: no API keys, one consistent voice per pet."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import Config
from ..proc import print_json
from ..sounds import babble_play, build_sounds, play_sound, sound_list, sound_path, wav_duration_seconds
from .common import add_speaker_stream_arg, command


def cmd_sound_list(config: Config, args: argparse.Namespace) -> None:
    print_json(sound_list(config))


def cmd_sound(config: Config, args: argparse.Namespace) -> None:
    if args.no_send:
        path = sound_path(config, args.name)
        print_json({"sound": args.name, "audio": str(path), "duration": round(wav_duration_seconds(path), 3)})
    else:
        print_json(play_sound(config, args.name, args.speaker_stream))


def cmd_sound_build(config: Config, args: argparse.Namespace) -> None:
    print_json(build_sounds(config, args.force))


def cmd_babble(config: Config, args: argparse.Namespace) -> None:
    print_json(babble_play(config, args.text, args.no_send, args.speaker_stream))


def register(sub: Any) -> None:
    command(sub, "sound-list", "List the pet's procedural sounds with their durations in its own voice.", cmd_sound_list)

    sound_p = command(sub, "sound", "Play a procedural pet sound (chirp, happy...) through the camera speaker.", cmd_sound)
    sound_p.add_argument("name", help="Sound name; see sound-list.")
    sound_p.add_argument("--no-send", action="store_true", help="Only render and print the audio path.")
    add_speaker_stream_arg(sound_p)

    build_p = command(sub, "sound-build", "Pre-render every sound in this pet's voice and print the paths.", cmd_sound_build)
    build_p.add_argument("--force", action="store_true", help="Render again even if already cached.")

    babble_p = command(sub, "babble", "Say text as creature babble (no words, no API key) on the camera speaker.", cmd_babble)
    babble_p.add_argument("text")
    babble_p.add_argument("--no-send", action="store_true", help="Only render and print the audio path.")
    add_speaker_stream_arg(babble_p)
