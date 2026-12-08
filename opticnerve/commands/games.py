"""Party games judged locally by computer vision: red light / pica pared and statues."""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Tuple

from .. import memory
from ..body import Body, RecordingBody, body_lease, require_numpy
from ..config import Config
from ..errors import ConfigError
from ..games import GAMES
from ..games.engine import EventLog, GameController, GameOptions, games_dir
from ..games.red_light import DEFAULT_TURN_SECONDS, MAX_TURN_SECONDS, RedLightGame, parse_turn
from ..games.statues import (
    DEFAULT_MAX_DANCE,
    DEFAULT_MIN_DANCE,
    DEFAULT_MUSIC_PROMPT,
    DEFAULT_MUSIC_SECONDS,
    DEFAULT_VIDEO_LATENCY,
    DryRunSpeaker,
    ExternalMusic,
    MusicTrack,
    SpeakerMusic,
    StatuesGame,
    check_music_request,
    generated_music,
    validate_video_latency,
)
from ..games.vision import DEFAULT_THRESHOLD, HogPersonDetector, PlayerDetector
from ..paths import resolve_cwd_path
from ..proc import print_json
from ..vision import require_cv2
from .common import add_speaker_stream_arg, add_video_source_arg, command

INTERRUPTED_EXIT_CODE = 130
DEFAULT_FPS = 5.0
DEFAULT_WIDTH = 640
MIN_WIDTH = 160
MAX_WIDTH = 1920


def build_detector() -> PlayerDetector:
    """The player detector of live and dry-run games (tests replace it)."""
    return HogPersonDetector()


def frame_size(width: int) -> Tuple[int, int]:
    if not MIN_WIDTH <= width <= MAX_WIDTH or width % 16:
        raise ConfigError(f"--width must be a multiple of 16 within {MIN_WIDTH}..{MAX_WIDTH}; got {width}")
    return width, width * 9 // 16


def game_options(args: argparse.Namespace) -> GameOptions:
    options = GameOptions(
        rounds=args.rounds,
        min_wait=args.min_wait,
        max_wait=args.max_wait,
        min_observe=args.observe_min,
        max_observe=args.observe_max,
        kids=args.kids,
        seed=args.seed,
        max_players=args.max_players,
        setup_seconds=args.setup_seconds,
        calibrate_seconds=args.calibrate_seconds,
        grace_seconds=args.grace,
        threshold=args.threshold,
        save_replay=args.save_replay,
    )
    options.validate()
    return options


def check_run_args(args: argparse.Namespace) -> None:
    require_cv2()
    require_numpy()
    if args.time_scale is not None and not args.dry_run:
        raise ConfigError("--time-scale only applies to --dry-run")
    if args.time_scale is not None and args.time_scale < 0:
        raise ConfigError(f"--time-scale must be >= 0; got {args.time_scale}")
    frame_size(args.width)


@contextmanager
def open_body(config: Config, args: argparse.Namespace, events: EventLog) -> Iterator[Any]:
    """Use a RecordingBody for rehearsals or reserve the camera for a live game."""
    width, height = frame_size(args.width)
    with ExitStack() as stack:
        if args.dry_run:
            body: Any = RecordingBody(
                config,
                video_source=args.video_source,
                fps=args.fps,
                width=width,
                height=height,
                time_scale=1.0 if args.time_scale is None else args.time_scale,
                on_action=lambda entry: events.emit("action", **entry),
            )
        else:
            stack.enter_context(body_lease(config))
            body = Body(config, args.speaker_stream, video_source=args.video_source, fps=args.fps, width=width, height=height)
        stack.callback(body.close)
        yield body


def play(config: Config, game: GameController, dry_run: bool) -> int:
    """Run the game; a live game that played at least one round counts in the pet's memory."""
    result = game.run()
    if not dry_run and result.rounds_played > 0:
        memory.count("game")
    if result.interrupted:
        print("interrupted", file=sys.stderr)
        return INTERRUPTED_EXIT_CODE
    return 0


def cmd_game_list(args: argparse.Namespace) -> None:
    print_json([{"name": name, "description": description} for name, description in GAMES.items()])


def cmd_red_light(config: Config, args: argparse.Namespace) -> int:
    check_run_args(args)
    options = game_options(args)
    turn = parse_turn(args.turn, args.turn_seconds, dry_run=args.dry_run)
    detector = build_detector()
    events = EventLog(RedLightGame.game)
    with open_body(config, args, events) as body:
        game = RedLightGame(body, detector, options, turn, require_turn_motion=not args.dry_run, events=events)
        return play(config, game, args.dry_run)


def music_factory(config: Config, args: argparse.Namespace, options: GameOptions, events: EventLog) -> Callable[[Any], Any]:
    """Check the music choice up front (fail fast); the player needs the body, and generated music, which spends
    ElevenLabs credits, is made only once the camera is reserved."""
    if args.music_external:
        return lambda body: ExternalMusic()
    if args.music_generate:
        if args.dry_run:
            raise ConfigError("--music-generate spends ElevenLabs credits; for a dry run pass a local file with --music FILE")
        if args.music_seconds < options.max_wait:
            raise ConfigError(
                f"--music-seconds ({args.music_seconds:g}) must be at least the longest dance, --max-wait ({options.max_wait:g})"
            )
        check_music_request(config, args.music_prompt)

        def track() -> Path:
            return generated_music(config, args.music_prompt, args.music_seconds, args.seed)

    else:
        path = resolve_cwd_path(args.music)
        if not path.is_file():
            raise ConfigError(f"Music file does not exist: {path}")

        def track() -> Path:
            return path

    def make(body: Any) -> SpeakerMusic:
        speaker = DryRunSpeaker(events) if args.dry_run else body.speaker
        return SpeakerMusic(speaker, MusicTrack(track(), games_dir(), options.max_wait))

    return make


def cmd_statues(config: Config, args: argparse.Namespace) -> int:
    check_run_args(args)
    options = game_options(args)
    # Before the music: --music-generate spends ElevenLabs credits.
    validate_video_latency(args.video_latency)
    detector = build_detector()
    events = EventLog(StatuesGame.game)
    make_music = music_factory(config, args, options, events)
    with open_body(config, args, events) as body:
        music = make_music(body)
        try:
            game = StatuesGame(body, detector, options, music, video_latency=args.video_latency, events=events)
        except BaseException:
            music.close()
            raise
        return play(config, game, args.dry_run)


def add_game_args(parser: argparse.ArgumentParser, min_wait: float, max_wait: float, wait_help: str) -> None:
    parser.add_argument("--rounds", type=int, default=5, help="Rounds to play (default 5).")
    parser.add_argument(
        "--min-wait", type=float, default=min_wait, help=f"{wait_help} Shortest, in seconds (default {min_wait:g})."
    )
    parser.add_argument("--max-wait", type=float, default=max_wait, help=f"Longest, in seconds (default {max_wait:g}).")
    parser.add_argument("--observe-min", type=float, default=2.0, help="Shortest freeze the pet judges, in seconds (default 2).")
    parser.add_argument("--observe-max", type=float, default=4.0, help="Longest freeze the pet judges, in seconds (default 4).")
    parser.add_argument("--kids", action="store_true", help="Easy mode: motion limits x1.5 and a 1 s grace period.")
    parser.add_argument(
        "--grace", type=float, default=None, help="Seconds to stop moving before judging (default 0.5, kids 1.0)."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Share of a player's box that may change between two frames before it counts as moving (default {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed of the random timings; the start event prints the seed used."
    )
    parser.add_argument("--max-players", type=int, default=6, help="Most players judged at once (default 6).")
    parser.add_argument("--setup-seconds", type=float, default=2.0, help="Video seconds spent finding the players (default 2).")
    parser.add_argument(
        "--calibrate-seconds", type=float, default=2.0, help="Video seconds of the still calibration at the start (default 2)."
    )
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help=f"Frames per second analyzed (default {DEFAULT_FPS:g}).")
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help=f"Analysis width in pixels, 16:9 (default {DEFAULT_WIDTH}, i.e. 640x360).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No PTZ and no speaker: print what the pet would do. Pair it with --video-source loop-file:<clip>.",
    )
    parser.add_argument(
        "--time-scale", type=float, default=None, help="Dry runs only: scale recorded moves and lines (0 = instant, default 1)."
    )
    parser.add_argument(
        "--save-replay",
        action="store_true",
        help="Keep the reference and caught frames under <runtime>/games/<timestamp>/ (default: never written to disk).",
    )
    add_video_source_arg(parser)
    add_speaker_stream_arg(parser)


def register(sub: Any) -> None:
    game_p = sub.add_parser(
        "game",
        help="Party games judged locally by computer vision (red light / pica pared, statues).",
        description="Party games judged locally by computer vision. Each live game reserves the camera head and speaker.",
    )
    games = game_p.add_subparsers(dest="game", required=True, metavar="<game>")
    command(games, "list", "List the available games.", cmd_game_list, needs_config=False)

    red_p = command(games, "red-light", "Red light, green light / un, dos, tres, pica pared.", cmd_red_light)
    add_game_args(red_p, 2.0, 5.0, "Green light: how long players may move while the pet looks away.")
    red_p.add_argument(
        "--turn",
        default="pan",
        help="How the pet looks away: pan, tilt or preset:WALL/PLAYERS (two saved ONVIF presets; most accurate). Default pan.",
    )
    red_p.add_argument(
        "--turn-seconds",
        type=float,
        default=None,
        help=f"--turn pan: seconds panning right at full speed, then back left (default {DEFAULT_TURN_SECONDS:g}, at most {MAX_TURN_SECONDS:g}).",
    )

    statues_p = command(games, "statues", "Statues / freeze dance: freeze when the music stops.", cmd_statues)
    add_game_args(statues_p, DEFAULT_MIN_DANCE, DEFAULT_MAX_DANCE, "Dance: how long the music plays before a freeze.")
    music = statues_p.add_mutually_exclusive_group(required=True)
    music.add_argument("--music", metavar="FILE", default=None, help="Local audio file played through the camera speaker.")
    music.add_argument("--music-generate", action="store_true", help="Generate the music with ElevenLabs Music (paid, cached).")
    music.add_argument(
        "--music-external",
        action="store_true",
        help="Music plays on another device; the pet only calls the dance and the freeze.",
    )
    statues_p.add_argument("--music-prompt", default=DEFAULT_MUSIC_PROMPT, help="Prompt for --music-generate.")
    statues_p.add_argument(
        "--music-seconds",
        type=float,
        default=DEFAULT_MUSIC_SECONDS,
        help=f"Length for --music-generate, 3..60 s (default {DEFAULT_MUSIC_SECONDS:g}).",
    )
    statues_p.add_argument(
        "--video-latency",
        type=float,
        default=DEFAULT_VIDEO_LATENCY,
        help=f"Seconds the video lags behind the freeze; judging starts after it plus the grace (default {DEFAULT_VIDEO_LATENCY:g}).",
    )
