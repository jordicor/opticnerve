"""Talking: speech, music, pre-made phrases, personas and the go2rtc speaker link."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import Config
from ..personas import active_persona, list_personas, pet_name
from ..phrases import phrase_build, phrase_list, phrase_play
from ..proc import audio_duration_seconds, print_json
from ..speaker import send_audio_go2rtc, stop_audio_go2rtc
from ..voice import elevenlabs_music, elevenlabs_remote_voices, elevenlabs_tts, speak_text
from .common import add_speaker_stream_arg, command


def cmd_tts(config: Config, args: argparse.Namespace) -> None:
    print(elevenlabs_tts(config, args.text, args.out, args.voice))


def cmd_voices(config: Config, args: argparse.Namespace) -> None:
    if args.remote:
        print_json(elevenlabs_remote_voices(config))
    else:
        print_json(config.voice_aliases())


def cmd_music(config: Config, args: argparse.Namespace) -> None:
    audio = elevenlabs_music(config, args.prompt, args.out, args.seconds, not args.allow_vocals, args.seed)
    print_json({"audio": str(audio), "duration": audio_duration_seconds(str(audio))})


def cmd_play_music(config: Config, args: argparse.Namespace) -> None:
    audio = elevenlabs_music(config, args.prompt, args.out, args.seconds, not args.allow_vocals, args.seed)
    response = send_audio_go2rtc(config, str(audio), args.speaker_stream)
    print_json({"audio": str(audio), "duration": audio_duration_seconds(str(audio)), "go2rtc": response})


def cmd_send_audio(config: Config, args: argparse.Namespace) -> None:
    print_json(send_audio_go2rtc(config, args.audio_file, args.speaker_stream))


def cmd_stop_audio(config: Config, args: argparse.Namespace) -> None:
    stop_audio_go2rtc(config, args.speaker_stream)
    print_json({"stopped": True})


def cmd_say(config: Config, args: argparse.Namespace) -> None:
    print_json(speak_text(config, args.text, args.voice, args.speaker_stream))


def cmd_phrase(config: Config, args: argparse.Namespace) -> None:
    print_json(phrase_play(config, args.name, args.no_send, args.speaker_stream))


def cmd_phrase_build(config: Config, args: argparse.Namespace) -> None:
    print_json(phrase_build(config, args.only, args.force))


def cmd_phrase_list(config: Config, args: argparse.Namespace) -> None:
    print_json(phrase_list(config))


def cmd_persona_list(config: Config, args: argparse.Namespace) -> None:
    persona = active_persona(config)
    print_json(
        {
            "active": persona.name,
            "pet_name": pet_name(config, persona),
            "language": config.language,
            "speech": config.speech,
            "personas": list_personas(),
        }
    )


def add_music_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("prompt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--allow-vocals", action="store_true")


def register(sub: Any) -> None:
    tts_p = command(sub, "tts", "Generate an MP3 with ElevenLabs (does not play it).", cmd_tts)
    tts_p.add_argument("text")
    tts_p.add_argument("--out", default=None)
    tts_p.add_argument("--voice", default=None, help="Voice alias (default, excited) or a 20-character ElevenLabs voice id.")

    voices_p = command(sub, "voices", "List configured ElevenLabs voice aliases.", cmd_voices)
    voices_p.add_argument("--remote", action="store_true", help="List the voices in your ElevenLabs account instead.")

    music_p = command(sub, "music", "Generate short music with ElevenLabs Music (paid plans).", cmd_music)
    add_music_args(music_p)

    play_music_p = command(sub, "play-music", "Generate short music and play it through the camera speaker.", cmd_play_music)
    add_music_args(play_music_p)
    add_speaker_stream_arg(play_music_p)

    send_audio_p = command(sub, "send-audio", "Play an existing audio file through the camera speaker.", cmd_send_audio)
    send_audio_p.add_argument("audio_file")
    add_speaker_stream_arg(send_audio_p)

    stop_audio_p = command(sub, "stop-audio", "Stop whatever the camera speaker is playing.", cmd_stop_audio)
    add_speaker_stream_arg(stop_audio_p)

    say_p = command(sub, "say", "Say a line through the camera speaker (voice or babble, see OPTICNERVE_SPEECH).", cmd_say)
    say_p.add_argument("text")
    say_p.add_argument("--voice", default=None, help="Voice alias or id, only with OPTICNERVE_SPEECH=voice.")
    add_speaker_stream_arg(say_p)

    phrase_p = command(sub, "phrase", "Play a pre-made line of the active persona.", cmd_phrase)
    phrase_p.add_argument("name")
    phrase_p.add_argument("--no-send", action="store_true", help="Only render and print the audio path.")
    add_speaker_stream_arg(phrase_p)

    phrase_build_p = command(
        sub, "phrase-build", "Pre-render the persona's lines with ElevenLabs (OPTICNERVE_SPEECH=voice).", cmd_phrase_build
    )
    phrase_build_p.add_argument("--only", default=None, help="Build a single phrase by name.")
    phrase_build_p.add_argument("--force", action="store_true", help="Rebuild even if already cached.")

    command(sub, "phrase-list", "List the active persona's lines with cache status.", cmd_phrase_list)
    command(sub, "persona-list", "List personas and show the active persona, name, language and speech mode.", cmd_persona_list)
