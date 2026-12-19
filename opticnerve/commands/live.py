"""'live': the always-on pet that talks back through a realtime model when someone speaks to it."""

from __future__ import annotations

import argparse
import dataclasses
import random
import threading
import time
import wave
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from .. import paths, pin
from ..config import (
    REALTIME_PROVIDERS,
    REALTIME_SPEECH_EAGERNESS,
    REALTIME_TRANSPORTS,
    Config,
    camera_place,
    camera_places,
    load_camera_profiles,
)
from ..errors import ConfigError
from ..launcher import cli_name
from ..media import parse_media_source
from ..mind.arrival import ARRIVAL_MODES
from ..mind.brain import DEFAULT_CHATGPT_MODEL, DEFAULT_REASONING_EFFORT, MIND_BRAINS, REASONING_EFFORTS
from ..mind.loop import DAY_INTERVAL_SECONDS, NIGHT_INTERVAL_SECONDS
from ..pet.hearing import KEEP_DAYS
from ..security import mask_secret
from .common import add_audio_source_arg, add_speaker_stream_arg, add_video_source_arg, command
from .pet import DEFAULT_ARRIVE_MINUTES, DEFAULT_EMPTY_MINUTES, PET_FPS, PET_HEIGHT, PET_WIDTH
from .realtime import add_audio_processing_args, add_proactive_vision_arg, check_barge_in

DEFAULT_LIVE_IDLE_SECONDS = 20.0
OPEN_ON = ("attention", "name", "voice")
MIC_CHUNK_MS = 20
CONVERSATION_JOIN_SECONDS = 30.0
MIND_JOIN_SECONDS = 150.0
KEEPER_JOIN_SECONDS = 15.0
# A night of the memory may be waiting for its brain.
SLEEP_JOIN_SECONDS = 150.0
# A conversation hears about the recordings kept in the last hours.
HEARD_CONTEXT_HOURS = 12.0

LIVE_HELP = (
    "Run the pet and let it talk: it lives as in 'pet' (local senses, no AI, nothing leaves this machine) and, "
    "when someone speaks, pauses and holds a realtime conversation (Gemini Live, OpenAI Realtime, xAI or ElevenLabs Agents) with its "
    "voice, head and sounds. After --idle-timeout seconds without talking it goes back to being a pet and waits "
    "for the next voice, unless --proactive-vision keeps visual observations active. Room audio (and pictures "
    "when requested, or periodically with --proactive-vision) goes to the provider only while a "
    "conversation runs. No conversations during OPTICNERVE_QUIET_HOURS or once OPTICNERVE_REALTIME_DAILY_MINUTES are used up; "
    "the pet goes on. With --mind, an inner mind (your ChatGPT plan or an Ollama vision model) also looks at one "
    "camera frame every few minutes and decides what the pet does on its own: explore and map the room, notice the "
    "light and the dawn, a gesture, rarely a few words or a conversation it opens itself (it looks for the person "
    "first); it keeps a house diary and stays silent in quiet hours. With --greet it starts by looking for someone "
    "and talking to them. By default (--open-on attention) a voice opens a conversation only when someone faces the "
    "camera while talking or says the pet's name (the name needs a local STT: OPTICNERVE_STT_URL or local-whisper); "
    "voices in the room that are not for the pet open nothing; with --open-on name only its name does (a TV on). "
    "During a conversation the head keeps the face of whoever talks in the middle of the picture. With --discreet "
    "the pet makes no sound of its own and only talks when someone talks to it. With --mute it makes no sound at "
    "all and holds no conversations "
    "(no realtime key, no cost per minute): a voice for the pet gets an answer of the head instead (it turns to "
    "whoever called it, nods and keeps them in view while they talk), and the mind keeps watch on its own. Prints "
    "one JSON object per line. Stop it with Ctrl-C."
)
# 'live --mute' hears at the rate a local STT works at (no provider sets it).
MUTED_AUDIO_RATE = 16000
# What only conversations use, refused with --mute.
CONVERSATION_FLAGS = (
    ("provider", "--provider"),
    ("transport", "--transport"),
    ("model", "--model"),
    ("voice", "--voice"),
    ("speech_eagerness", "--speech-eagerness"),
    ("max_minutes", "--max-minutes"),
    ("speaker_stream", "--speaker-stream"),
)


def live_cameras(config: Config, args: argparse.Namespace) -> List[Config]:
    """The cameras this 'live' drives: the selected one, or with --place every camera of that place (the
    camera of the .env when it has a host, and every profile there)."""
    if args.place is None:
        return [config]
    if args.camera is not None:
        raise ConfigError("--place runs every camera of a place; drop --camera")
    place = args.place.strip().lower()
    overrides = {
        key: value for key, value in {"persona": args.persona, "language": args.language, "speech": args.speech}.items()
        if value is not None
    }  # fmt: skip
    cameras = []
    # The place of each camera first: another place's profile is never loaded.
    for name, profile in (("", {}), *load_camera_profiles().items()):
        if camera_place(name, profile) != place:
            continue
        camera = Config.load(name)
        if config.product_instructions:
            camera = dataclasses.replace(
                camera,
                persona=config.persona,
                pet_name=camera.pet_name or config.pet_name,
                product_instructions=config.product_instructions,
                product_help=config.product_help,
                product_app_languages=config.product_app_languages,
                elevenlabs_voice_ids=config.elevenlabs_voice_ids,
            )
        if (camera.camera_profile, camera.place) != (name, place):
            raise ConfigError(
                f"The camera profile {name!r} of {paths.cameras_file()} loads as {camera.camera_profile!r} in the place "
                f"{camera.place!r}: write profile names without spaces around them"
            )
        if name or camera.host:
            cameras.append(dataclasses.replace(camera, **overrides) if overrides else camera)
    if not cameras:
        raise ConfigError(f"No camera is in the place {args.place!r}; the places here: {', '.join(camera_places())}")
    if len(cameras) > 1:
        for flag, value in (
            ("--video-source", args.video_source),
            ("--audio-source", args.audio_source),
            ("--speaker-stream", args.speaker_stream),
        ):
            if value is not None:
                raise ConfigError(f"{flag} is one camera's: with --place every camera uses its own, from its profile")
        # OPTICNERVE_VIDEO_SOURCE and OPTICNERVE_AUDIO_SOURCE are every camera's: anything but each camera's own stream
        # would show and hear the same room at every camera of the place.
        from ..devices import speaker_config

        speakers = set()
        for camera in cameras:
            if not camera.is_usb_camera:
                for name, media, spec in (
                    ("OPTICNERVE_VIDEO_SOURCE", "video", camera.video_source),
                    ("OPTICNERVE_AUDIO_SOURCE", "audio", camera.audio_source),
                ):
                    if parse_media_source(spec, media).kind != "camera":
                        raise ConfigError(
                            f"{name} ({spec}) would be every camera's: with --place each camera uses its own stream"
                        )
            if not args.mute:
                output = speaker_config(camera).camera_profile
                if output in speakers:
                    raise ConfigError(
                        "Two bodies share the same speaker. Run one with --camera, or give each body a separate speaker."
                    )
                speakers.add(output)
    return cameras


class _Engines:
    """Every pet engine of the place, stopped together by a signal (stop_on_signals)."""

    def __init__(self, engines: Sequence[Any]):
        self._engines = engines

    def stop_from_signal(self, name: str) -> None:
        for engine in self._engines:
            engine.stop_from_signal(name)


def _wait_ignoring_ctrl_c(finished: threading.Event) -> None:
    while True:
        try:
            if finished.wait(0.5):
                return
        except KeyboardInterrupt:
            continue


class LiveCamera:
    """One camera of a 'live': its pet, its conversations at the place's voice arbiter, its inner mind.
    Built in three steps so that nothing opens before every camera checked its settings: the constructor
    checks (keys, sources, models), open() takes the devices, run() lives until its pet engine stops."""

    def __init__(self, config: Config, args: argparse.Namespace, hub: Any, mind_brain: Any, rooms: Sequence[str]):
        from ..brains.chatgpt import plan_searcher
        from ..hub import camera_name
        from ..live import live_rules, local_transcriber
        from ..media import parse_media_source, validate_source_file
        from ..mind.camera_model import model_named
        from ..mind.panorama import Panorama
        from ..pet.faces import FaceWatch, people_recognizer
        from ..pet.hearing import SoundClips, SoundLevels
        from ..pet.rules import load_rules
        from ..places import Elsewhere, mark_vision
        from ..probes import load_echo_calibration
        from ..realtime import VisionState, budget, require_proactive_video
        from ..realtime.tools import LANGUAGE_NAMES, MoveSounds

        config.require_camera()
        self.config = config
        self.args = args
        self.hub = hub
        self.control = None
        self.ready = threading.Event()
        self.hands = threading.Lock()
        self.gaze = self.conversations = self.present_people = None
        self.presets = []
        self.name = camera_name(config)
        self.log = hub.log_for(self.name)
        self.mind_brain = mind_brain
        self.rooms = list(rooms)
        self.language = LANGUAGE_NAMES.get(config.language, config.language)
        # --mute: no conversations, so no provider, key, budget, speaker or recognition of people.
        self.muted = args.mute
        self.provider_name: Optional[str] = None
        self.max_minutes: Optional[float] = None
        self.probe: Any = None
        self.searcher: Any = None
        # The other places see whether images are off at this camera (someone here asked): then they get none.
        self.vision = VisionState(args.vision, on_change=lambda mode: mark_vision(config.camera_profile, mode))
        if not self.muted:
            self.provider_name = args.provider or config.realtime_provider
            self.max_minutes = args.max_minutes if args.max_minutes is not None else config.realtime_max_minutes
            if not self.max_minutes > 0:
                raise ConfigError(f"The conversation limit must be greater than 0 minutes; got {self.max_minutes:g}")
            # Keys, models and vision are checked before any device opens; each conversation gets a fresh adapter.
            self.probe = self.make_provider()
            check_barge_in(self.probe, args.no_barge_in)
            if args.proactive_vision:
                if not config.share_images:
                    raise ConfigError("The owner turned image sharing off. Drop --proactive-vision.")
                from ..pet.senses import require_vision

                require_proactive_video(self.probe)
                require_vision()
            # A PIN that is not a hash fails now, not when the owner says it.
            pin.current()
            # A provider without a search of its own (OpenAI) searches through the ChatGPT plan, when signed in.
            self.searcher = None if self.probe.web_search else plan_searcher(self.language)
            budget.validate_limit(config.realtime_daily_minutes)
        # The other places the owner may look at from here (look_at_place, in a conversation).
        self.elsewhere = None if self.muted else Elsewhere(config.place)
        # Every face check of the vision sense lands here: searches, the gaze and the attention check read it.
        self.watch = None if args.no_faces else FaceWatch()
        # Who is in view when a conversation opens, among the people enrolled at this place (people.py).
        self.recognizer = None if args.no_faces or self.muted else people_recognizer(config)
        self.camera = model_named(config.camera_model)
        self.panorama = Panorama(self.camera, config.camera_profile)
        # How loud the house has been (for the mind) and, with --keep-sounds, recordings of its loud noises.
        self.levels = SoundLevels()
        self.heard = SoundClips(config.camera_profile)
        self.heard_tools = args.keep_sounds or bool(self.heard.entries())
        self.transcribe = local_transcriber(config, config.language)
        if args.open_on == "name" and self.transcribe is None:
            raise ConfigError(
                "--open-on name listens for the pet's name and needs a local STT (local-whisper or OPTICNERVE_STT_URL): "
                f"run '{cli_name()} setup --hearing'"
            )
        if self.transcribe is not None and args.open_on != "voice":
            # The included test clip is heard once now: the model is loaded and has run, so the first name check
            # is quick and a model that cannot run (a missing GPU library) fails before anything moves.
            with wave.open(str(paths.data_file("hearing") / f"check.{config.language}.wav"), "rb") as clip:
                self.transcribe(clip.readframes(clip.getnframes()), clip.getframerate())
        # A discreet pet does not fidget either: no idle life, and the mind's looks have a purpose.
        rules = load_rules(config, idle_life=not args.discreet)
        self.rules, self.replaced_rules = live_rules(rules, keep_watch=mind_brain is not None)
        self.watch_rules, _ = live_rules(rules, keep_watch=True)
        self.video_source = args.video_source or config.video_source
        self.audio_source = args.audio_source or config.audio_source
        validate_source_file(parse_media_source(self.video_source, "video"))
        validate_source_file(parse_media_source(self.audio_source, "audio"))
        from ..realtime.processing import processing_mode

        self.processing_mode = "off" if self.muted else processing_mode(config.camera_profile, args.audio_processing)
        self.echo = None if self.muted or self.processing_mode != "off" else load_echo_calibration(config.camera_profile)
        self.engine: Any = None
        # Whether long turns of the head get a soft sound in conversations (the movement_sounds tool switches it).
        self.move_sounds = MoveSounds()

    def mode_changed(self, mode):
        if mode == "privacy":
            self.ready.clear()
            self.vision.set_enabled(False)
            if self.conversations:
                self.conversations.stop()
            if self.mind:
                self.mind.stop()
            self.engine.stop()
        elif mode == "quiet" and self.conversations and not self.muted:
            self.conversations.end_current(unless_named=True)
        elif mode == "guardian":
            self.end_conversation()
            if self.engine.state == "sleeping":
                self.engine.wake()

    def end_conversation(self, game=None):
        if self.conversations and not self.muted:
            self.conversations.end_current(game)

    def _voice_allowed(self):
        return (
            self.control.mode == "companion" or (self.control.mode == "quiet" and self.transcribe is not None)
        ) and not self.control.playing()

    def _record_event(self, event):
        from ..panel.live_control import EVENTS

        entry = EVENTS.get(event.kind)
        if entry:
            kind, text = entry
            if kind == "someone" and self.present_people:
                seen = self.present_people()
                if seen and seen.seen and seen.only_guests and not seen.unclear:
                    kind, text = "stranger", "Someone unrecognized came into view"
            self.control.diaries[self.name].append(text, self.config.now(), kind=kind)

    def _turn_sound(self) -> None:
        """A soft sound as the head turns back to whoever talks, when movement sounds are on and the pet is quiet."""
        from ..realtime.tools import FILLER_SOUNDS
        from ..sounds import sound_path

        if self.move_sounds.on and self.voice is not None and not self.voice.speaking():
            self.voice.mix_sound(sound_path(self.config, random.choice(FILLER_SOUNDS)))

    def make_provider(self) -> Any:
        from ..realtime import create_provider

        return create_provider(
            self.config,
            self.provider_name,
            model=self.args.model or self.config.realtime_model,
            voice=self.args.voice or self.config.realtime_voice,
            vision=self.vision.mode,
            telephone=True,
            transport=self.args.transport or self.config.realtime_transport,
            speech_eagerness=self.args.speech_eagerness or "",
        )

    def open(self, stack: ExitStack) -> None:
        from ..body import Body, DiscreetBody, FrameStream, RecordingBody, body_lease
        from ..live import VOICE_VOLUME_FILE, Attention, SharedVoice, VoiceVolume, print_record
        from ..mind.house import HouseMap
        from ..mind.loop import InnerMind
        from ..mind.panorama import plan_labeler
        from ..pet.engine import PetEngine, wake_request_file
        from ..pet.faces import RECOGNITION_FRAMES, RECOGNITION_SIZE, KeyframeFeed
        from ..pet.hearing import ClipKeeper
        from ..pet.pictures import fresh_picture
        from ..places import mark_vision
        from ..realtime.audio import VoiceBus
        from ..realtime.processing import create_processor
        from ..realtime.session import voice_tail_seconds
        from .pet import build_senses

        config, args = self.config, self.args
        from ..devices import speaker_config

        output_config = config if self.muted else speaker_config(config)
        self.stack = stack
        self.processor = create_processor(self.processing_mode, self.probe, output_config.speaker_volume)
        if self.processor is not None:
            stack.callback(self.processor.close)
        sense_args = argparse.Namespace(
            no_video=False,
            no_audio=False,
            no_faces=args.no_faces,
            arrive_after_minutes=args.arrive_after_minutes,
            empty_after_minutes=args.empty_after_minutes,
            privacy_sleep=False,
        )
        body_options: Any = {
            "video_source": self.video_source,
            "audio_source": self.audio_source,
            "fps": PET_FPS,
            "width": PET_WIDTH,
            "height": PET_HEIGHT,
            "audio_rate": MUTED_AUDIO_RATE if self.muted else self.probe.input_rate,
            "audio_chunk_ms": MIC_CHUNK_MS,
            "audio_processor": self.processor,
        }
        stack.enter_context(body_lease(config, speaker=not self.muted))
        if self.control.senses_closed:
            return
        _cover_camera(self.control, config, args, False)
        # The camera is this process's now: the recordings past their days go (a reader never erases them).
        self.heard.expire()
        if self.control.senses_closed:
            return
        # People are recognized on the keyframes of the main stream: sharp, and almost no work to decode. A scan or
        # a recheck of the inner mind borrows that stream (the camera serves three at a time).
        self.keyframes = None
        self.household: Optional[Callable[[], Optional[bool]]] = None
        from_camera = parse_media_source(self.video_source, "video").kind == "camera"
        if self.recognizer is not None and from_camera:
            width, height = RECOGNITION_SIZE

            def keyframe_stream() -> FrameStream:
                return FrameStream(
                    config,
                    self.video_source,
                    width=width,
                    height=height,
                    camera_stream=config.rtsp_stream,
                    keyframes=True,
                    keep=RECOGNITION_FRAMES,
                )

            with self.control.lock:
                if self.control.senses_closed:
                    return
                self.keyframes = KeyframeFeed(keyframe_stream)
                stack.callback(self.keyframes.close)
        # While this 'live' holds the camera, it tells the other places whether images are off here.
        with self.control.lock:
            if self.control.senses_closed:
                return
            mark_vision(config.camera_profile, self.vision.mode)
        stack.callback(lambda: mark_vision(config.camera_profile, "off" if self.control.senses_closed else "on-demand"))
        # The camera speaker, shared by the pet's sounds and the conversations; never opened with --mute.
        self.voice: Any = None
        self.voice_volume: Any = None
        if not self.muted:
            bus = stack.enter_context(
                VoiceBus(
                    output_config,
                    args.speaker_stream,
                    self.probe.output_rate,
                    tail_seconds=voice_tail_seconds(self.echo),
                    on_render=None if self.processor is None else self.processor.render,
                )
            )
            # "Speak more softly" holds for this camera's next runs too.
            self.voice_volume = VoiceVolume(paths.camera_runtime_file(VOICE_VOLUME_FILE, output_config.camera_profile))
            self.voice = SharedVoice(bus, volume=self.voice_volume)
            stack.callback(self.voice.close)
        if args.dry_run_body:
            body: Any = RecordingBody(config, muted=self.muted, **body_options)
        elif self.muted:
            body = Body(config, muted=True, **body_options)
        else:
            body = Body(config, args.speaker_stream, speaker=self.voice, **body_options)
        self.body = body
        stack.callback(body.close)
        # The body the pet engine and the inner mind drive: with --discreet their own sounds are left out, while
        # the conversations keep the real body and its voice.
        self.pet_body: Any = DiscreetBody(body) if args.discreet else body
        self.mind = None
        if self.mind_brain is not None:
            self.mind = InnerMind(
                config,
                body=self.pet_body,
                brain=self.mind_brain,
                frame=lambda: fresh_picture(body),
                log=self.log,
                day_interval=args.mind_interval,
                night_interval=args.mind_night_interval,
                greet=args.greet,
                watch=self.watch,
                panorama=self.panorama,
                labeler=plan_labeler if args.mind == "chatgpt" and not args.no_house_scan else None,
                sound=self.levels,
                muted=self.muted or args.discreet,
                # Only a camera limits its streams; a file lent and opened again would start over.
                still_camera=self._lent_still_camera if self.keyframes is not None and from_camera else None,
                # "Close your eyes" in a conversation closes the mind's eyes too.
                vision=self.vision,
                initiative=lambda: self.control.mode == "companion" and not self.control.playing(),
            )
            self.mind.diary = self.control.diaries[self.name]
        self.house_map = self.mind.map if self.mind else HouseMap(config.camera_profile)
        self.heard = self.control.heard[self.name]
        self.keeper = None
        if args.keep_sounds:
            # Never while a conversation is open: the engine is paused then, and conversations are not recorded.
            # Nor while another camera of the place talks: it may hear that conversation too.
            self.keeper = ClipKeeper(
                self.heard,
                body.audio,
                allowed=lambda start: (
                    self.control.keep_sounds and not self.control.senses_closed and self.hub.unpaused_since(start)
                ),
                log=self.log,
                wall_clock=config.now,
            )
        observers = [
            observe for observe in (self.mind and self.mind.observe_event, self.keeper and self.keeper.observe) if observe
        ]

        def on_event(event: Any) -> None:
            if self.control.mode == "privacy":
                return
            self._record_event(event)
            for observe in observers:
                observe(event)

        self.engine = PetEngine(
            config,
            self.pet_body,
            self.rules,
            seed=args.seed,
            senses=build_senses(config, body, sense_args, self.video_source, self.audio_source, self.watch, self.levels),
            log=self.log,
            verbose=not args.quiet,
            wake_request_file=wake_request_file(config.camera_profile),
            on_event=on_event,
            mode=lambda: self.control.mode,
            watch_rules=self.watch_rules,
        )
        # This camera at the voice arbiter of its place (its own voice: with --dry-run-body the body only
        # pretends to play the pet's sounds, the conversations still speak; muted, it never plays), and in the
        # place's mosaic.
        with self.control.lock:
            if self.control.senses_closed:
                return
            self.microphone = body.audio()
        self.seat = self.hub.arbiter.seat(
            self.name,
            self.microphone,
            (lambda: False) if self.voice is None else self.voice.speaking,
            (lambda seconds: 0.0) if self.voice is None else self.voice.recent_level,
            None if self.watch is None else Attention(self.watch, "").looking,
        )
        self.hub.show(config.room, body, self.vision, self.engine)
        mind_brain = self.mind_brain
        print_record(
            self.log,
            "live",
            place=config.place,
            room=config.room,
            muted=self.muted,
            discreet=args.discreet,
            provider=self.provider_name,
            model=None if self.probe is None else self.probe.model,
            vision=args.vision,
            proactive_vision=args.proactive_vision,
            idle_timeout=args.idle_timeout,
            max_minutes=self.max_minutes,
            daily_budget_minutes=None if self.muted else config.realtime_daily_minutes,
            speaker_volume=None if self.muted else round(config.speaker_volume * 100),
            mic_gain_db=config.mic_gain_db,
            echo_calibrated=None if self.muted else self.echo is not None,
            audio_processing=self.processing_mode,
            replaced_rules=list(self.replaced_rules),
            mind=None
            if mind_brain is None
            else {"brain": mind_brain.name, "model": mind_brain.model, "fast": getattr(mind_brain, "fast", False)},
            arrival=args.arrival,
            greet=args.greet,
            faces=self.watch is not None,
            open_on=args.open_on,
            name_check="local STT" if self.transcribe is not None else None,
            web_search=None
            if self.probe is None
            else ("provider" if self.probe.web_search else ("chatgpt plan" if self.searcher is not None else None)),
            keep_sounds=args.keep_sounds,
            other_rooms=self.rooms or None,
            other_places=None if self.elsewhere is None else (list(self.elsewhere.places) or None),
        )

    def run(self, duration: Optional[float]) -> Dict[str, Any]:
        """Arrive, live until the pet engine stops, then stop this camera's threads (their first error is raised)."""
        from ..live import GazeKeeper, print_record
        from ..mind.arrival import SUBTLE_SPEED, arrive
        from ..mind.seek import look_around
        from ..pet.engine import wait_for_speaker
        from ..pet.rules import time_in_window

        config, args, body, engine, mind = self.config, self.args, self.body, self.engine, self.mind
        watch, vision, mind_brain = self.watch, self.vision, self.mind_brain
        conversations: Any = None
        started: List[str] = []
        summary: Optional[Dict[str, Any]] = None
        error: Optional[BaseException] = None
        try:
            if self.control.restart_senses or self.control.mode == "privacy":
                return {"reason": "stopped"}
            quiet = config.quiet_hours is not None and time_in_window(config.minute_of_day(), config.quiet_hours)
            # A discreet or mute pet arrives as in quiet hours: slow and silent.
            arrival = arrive(
                self.pet_body,
                args.arrival if self.control.mode == "companion" else "none",
                quiet=quiet or args.discreet or self.muted,
            )
            wait_for_speaker(body)
            print_record(self.log, "arrival", **arrival)
            if self.control.restart_senses or self.control.mode == "privacy":
                return {"reason": "stopped"}
            if vision.mode == "on-demand" and not args.dry_run_body and self.panorama.exists:
                from ..mind.loop import frame_light
                from ..pet.pictures import fresh_picture

                # Before autonomous turns begin: compare this body with its own saved room.
                image = fresh_picture(body)
                orientation = self.panorama.locate(image, body.position(), frame_light(image)[0])
                print_record(self.log, "orientation", **orientation)
            if mind is not None and "pan_range" in arrival:
                low, high = arrival["pan_range"]
                mind.diary.append(
                    f"arrived in the body; the head turns from pan {low:+.2f} to {high:+.2f}", config.now(), kind="arrival"
                )
            gaze = None
            if watch is not None:
                speaking = (lambda: False) if self.voice is None else self.voice.speaking
                gaze = GazeKeeper(
                    body,
                    watch,
                    self.log,
                    speaking=speaking,
                    model=self.camera,
                    vision=vision,
                    turn_sound=None if self.voice is None else self._turn_sound,
                )
                if self.muted:
                    gaze.may_follow = lambda: False
                gaze.start()
                self.stack.callback(gaze.close)

            def seek(check: Callable[[], None] = lambda: None) -> Any:
                """Look around for whoever talks; ``check`` (it raises to end the search) runs before each move."""
                assert watch is not None and gaze is not None
                revision = vision.revision

                def before_move() -> None:
                    vision.require(revision)
                    check()

                with gaze.hold():
                    return look_around(body, watch, self.camera, mind_brain, check_vision=before_move)

            # Conversations, or with --mute the answers of the head.
            conversations = self._silent_replies(gaze, seek) if self.muted else self._conversations(gaze, seek)
            if mind is not None:
                # A discreet pet never opens a conversation itself: only a voice for it does.
                speaks = not (self.muted or args.discreet)
                mind.attach(
                    engine,
                    call=conversations.call if speaks else None,
                    household=self.household if speaks else None,
                )
            self.gaze, self.conversations = gaze, conversations
            if self.control.serve and not config.is_usb_camera:
                self.presets = body.ptz.presets()
            if self.control.restart_senses or self.control.mode == "privacy":
                return {"reason": "stopped"}
            self.frames = body.frames()
            self.ready.set()
            conversations.start()
            started.append("conversations")
            if mind is not None:
                mind.start()
                started.append("mind")
            summary = engine.run(duration)
        except BaseException as exc:
            error = exc
        self.ready.clear()
        self.control.cancel.set()
        stopped = self._stop_threads(
            conversations if "conversations" in started else None, "mind" in started, privacy=self.control.restart_senses
        )
        if error is not None:
            raise error
        if stopped is not None:
            raise stopped
        assert summary is not None and conversations is not None
        if mind is not None and self.control.mode != "privacy":
            # The mind may have left the head looking at the ceiling: back to where the pet arrived.
            home = arrival["start"]
            print_record(self.log, "head_home", **body.look_at(home[0], home[1], SUBTLE_SPEED))
        print_record(
            self.log,
            "live_summary",
            reason=summary["reason"],
            conversations=None if self.muted else conversations.conversations,
            head_replies=conversations.answered if self.muted else None,
            mind_turns=None if mind is None else mind.turns,
            mind_error=None if mind is None or mind.error is None else str(mind.error),
            sounds_kept=None if self.keeper is None else self.keeper.kept,
            audio_processing=None if self.processor is None else self.processor.stats(),
            microphone=None if self.processor is None or self.control.restart_senses else self.microphone.stats(),
        )
        return summary

    def _conversations(self, gaze: Any, seek: Callable[[], Any]) -> Any:
        """The conversations of this camera: a voice for the pet opens one, the inner mind may open one too."""
        from ..live import ConversationLoop, conversation_context, presence_line
        from ..memory import Audience
        from ..pet.faces import settled_frames
        from ..pet.hearing import voice_style
        from ..pet.pictures import fresh_picture
        from ..talk import TalkMemory

        config, args, body, engine, mind = self.config, self.args, self.body, self.engine, self.mind
        watch, vision, mind_brain = self.watch, self.vision, self.mind_brain
        talk = TalkMemory.of(config)
        looked: Dict[str, Any] = {"newest": None, "presence": None}
        # Asked from the conversation's threads and the inner mind's: one face recognition at a time.
        recognizing = threading.Lock()

        revision = self.control.enrollment_revision

        def presence() -> Any:
            nonlocal revision
            if self.control.mode == "privacy":
                return None
            with recognizing:
                if revision != self.control.enrollment_revision:
                    from ..pet.faces import people_recognizer

                    revision = self.control.enrollment_revision
                    if self.recognizer is None and not args.no_faces:
                        self.recognizer = people_recognizer(config)
                    looked["newest"] = None
                return recognize() if self.recognizer is not None else None

        def recognize() -> Any:
            recent = self.keyframes.frames() if self.keyframes is not None else body.frames().recent(1.0)
            frames = settled_frames(recent, body.seconds_since_motion(), time.monotonic())
            if not frames:
                # The picture does not show yet where the head points: whoever speaks is a guest the pet did not
                # see (None when nobody is enrolled here: nothing to tell).
                return self.recognizer([])
            newest = frames[-1][0]
            # Asked when a conversation opens and again at every memory tool: each new keyframe (one every 2 s)
            # is looked at, an older answer is not reused.
            if newest != looked["newest"]:
                looked.update(newest=newest, presence=self.recognizer([frame for _, frame in frames]))
            return looked["presence"]

        def household() -> Optional[bool]:
            # Whether everyone in view is someone of this place; None until the picture shows where the head points.
            audience = Audience.seen(config, presence())
            return audience.only_household if audience.looked else None

        self.household = household
        self.present_people = presence
        if gaze is not None:

            def may_follow():
                seen = presence()
                return bool(seen and len(seen.known) == 1 and not seen.others and not seen.unclear and seen.known[0].follow)

            gaze.may_follow = may_follow

        def present() -> str:
            seen = presence()
            # With vision off the model is not told who the camera sees.
            return "" if seen is None or vision.mode == "off" else presence_line(seen)

        # Gemini takes the latest lines as real turns: the instructions then only date them.
        seeded = self.probe.seeds_history

        def consolidate() -> None:
            self.control.consolidate(self.log)

        return ConversationLoop(
            config,
            engine=engine,
            body=body,
            voice=self.voice,
            mic=body.audio(),
            make_provider=self.make_provider,
            # Only the pet's own sounds (and their echo tail) keep a voice from opening a conversation:
            # a voice must win over any gesture, which pause() cuts short after its current step.
            self_gate=lambda: "speaking" if body.speaking() else None,
            session_options={
                "vision": vision,
                "proactive_vision": args.proactive_vision,
                "max_minutes": self.max_minutes,
                "idle_timeout": args.idle_timeout,
                "daily_budget_minutes": config.realtime_daily_minutes,
                "barge_in": not args.no_barge_in,
                "echo": self.echo,
                "local_activity": self.processor is not None,
                "video_source": self.video_source,
                "dry_run_body": args.dry_run_body,
                # With faces, a conversation can turn the head to find whoever talks (find_person); the
                # mind's brain, if any, answers when no face shows.
                "seeker": None if watch is None else seek,
                "picture": lambda: fresh_picture(body),
                "attention": self._attention(),
                "attention_now": self._attention,
                "play_game": lambda game, opts: self.control.lend_game(game, {**opts, "camera": self.name}, voice=True),
                # Privacy for the whole place reopens only from the panel or the routine: without the panel,
                # closing the eyes stays this conversation's image sharing.
                "close_eyes": (lambda name: self.control.hold_mode(name, "privacy")) if self.control.serve else None,
                "name_only": args.open_on == "name",
                # Who is in view when a conversation opens decides what its memory may tell and keep.
                "audience": lambda: Audience.seen(config, presence()),
                "context": lambda audience: conversation_context(
                    engine,
                    mind,
                    # Only people it does not know are in view: the conversations of this place are not for them.
                    talk=talk.context(seeded=seeded, hear=audience.may_hear),
                    places=self.panorama.places(),
                    orientation=self.panorama.orientation,
                    # The noises it kept are the house's, and their recordings can hold its voices.
                    heard=self.heard.entries(since=config.now() - timedelta(hours=HEARD_CONTEXT_HOURS))
                    if audience.only_household
                    else (),
                    present=present(),
                ),
                "searcher": self.searcher,
                "voice_style": voice_style,
                "heard": self.heard if self.heard_tools else None,
                "history": (lambda audience: talk.history(hear=audience.may_hear)) if seeded else None,
                # The other cameras of the place, all at once (look_everywhere), and the other places.
                "mosaic": self.hub.mosaic if self.rooms else None,
                "rooms": self.rooms,
                "elsewhere": self.elsewhere,
                # A conversation another camera of the place had with the same person moves here.
                "carry_on": lambda session: self.seat.carry_on(config.room, session),
                # "Move in silence" holds for the rest of the run, and for the gaze's turns back too.
                "move_sounds": self.move_sounds,
                "volume": self.voice_volume,
            },
            log=self.log,
            mode=lambda: self.control.mode,
            voice_allowed=self._voice_allowed,
            hands=self.hands,
            gaze=gaze,
            talk=talk,
            consolidate=None if mind_brain is None else consolidate,
            consolidating=self.hub.consolidating,
            seat=self.seat,
            # "Keep looking at the sofa until I say": the inner mind keeps that post after the conversation.
            post=None if mind is None else mind.keep_post,
        )

    def _silent_replies(self, gaze: Any, seek: Callable[[], Any]) -> Any:
        """--mute: a voice for the pet gets an answer of the head (live.SilentReplies), and the mind hears of it."""
        from ..live import SilentReplies

        return SilentReplies(
            engine=self.engine,
            body=self.body,
            mic=self.body.audio(),
            log=self.log,
            idle_timeout=self.args.idle_timeout,
            attention=self._attention(),
            gaze=gaze,
            # A search may show the mind's brain its pictures: not with images off (--vision off).
            seek=None if self.watch is None or self.vision.mode == "off" else seek,
            seat=self.seat,
            notify=None if self.mind is None else self.mind.observe_event,
            allowed=self._voice_allowed,
            attention_now=self._attention,
            hands=self.hands,
        )

    def _attention(self) -> Any:
        """Whether a voice is for the pet: None with --open-on voice (any voice is); with name, only its name
        counts; with attention, someone facing the camera or its name."""
        from ..live import Attention
        from ..personas import active_persona, pet_name

        if self.control is not None and self.control.mode == "quiet":
            return (
                Attention(None, pet_name(self.config, active_persona(self.config)), self.transcribe) if self.transcribe else None
            )
        if self.args.open_on == "voice":
            return None
        name = pet_name(self.config, active_persona(self.config))
        if self.args.open_on == "name":
            return Attention(None, name, self.transcribe)
        return None if self.watch is None else Attention(self.watch, name, self.transcribe)

    @contextmanager
    def _lent_still_camera(self) -> Iterator[Any]:
        """The full-resolution still camera of a scan or a recheck, on the main stream recognition lends it meanwhile."""
        from ..mind.panorama import StillCamera

        assert self.keyframes is not None
        with self.keyframes.lent(), StillCamera(self.config, self.body) as camera:
            yield camera

    def _stop_threads(self, conversations: Any, mind_started: bool, *, privacy: bool = False) -> Optional[BaseException]:
        """Stop this camera's threads and wait for each, even when another one failed; the first error."""
        steps: List[Callable[[], None]] = []
        if self.mind is not None:
            steps.append(self.mind.stop)
        if conversations is not None:
            steps.append(conversations.stop)
            steps.append(lambda: conversations.join(CONVERSATION_JOIN_SECONDS))
        if privacy:
            # Release shared capture before waiting for an already dispatched mind request.
            steps.append(self.microphone.close)
            if getattr(self, "frames", None) is not None:
                steps.append(self.frames.close)
            if self.keyframes is not None:
                steps.append(self.keyframes.close)
        if self.mind is not None and mind_started:
            steps.append(lambda: self.mind.join(MIND_JOIN_SECONDS))
        if self.keeper is not None:
            steps.append(lambda: self.keeper.join(KEEPER_JOIN_SECONDS))
        first: Optional[BaseException] = None
        for step in steps:
            try:
                step()
            except BaseException as exc:
                first = first or exc
        return first


def cmd_live(config: Config, args: argparse.Namespace) -> int:
    from ..live import MemorySleeper
    from ..mind.brain import create_mind_brain
    from ..panel.live_control import LiveControl
    from ..pet.engine import print_jsonl
    from ..realtime import require_websockets_connect
    from ..realtime.tools import LANGUAGE_NAMES

    if args.mute:
        given = [flag for name, flag in CONVERSATION_FLAGS if getattr(args, name) is not None]
        given += ["--no-barge-in"] if args.no_barge_in else []
        given += ["--proactive-vision"] if args.proactive_vision else []
        if given:
            raise ConfigError(f"--mute holds no conversations: drop {', '.join(given)}")
        if args.greet:
            raise ConfigError("--greet opens a conversation: --mute holds none")
        if args.discreet:
            raise ConfigError("--mute is already silent and holds no conversations: drop --discreet")
    else:
        if (args.transport or config.realtime_transport) == "websocket":
            require_websockets_connect()
    if args.discreet and args.greet:
        raise ConfigError("--greet makes the pet speak first: a discreet pet only speaks when someone talks to it")
    if args.discreet and args.proactive_vision:
        raise ConfigError("--proactive-vision allows unprompted observations: drop --discreet or --proactive-vision")
    # Checked before any head moves (the arrival comes before the pet engine and the conversations would).
    if args.duration is not None and not args.duration > 0:
        raise ConfigError(f"--duration must be > 0 seconds; got {args.duration:g}")
    if not args.idle_timeout > 0:
        raise ConfigError(f"The idle timeout must be greater than 0 seconds; got {args.idle_timeout:g}")
    configs = live_cameras(config, args)
    args = argparse.Namespace(**vars(args))
    args.mind = args.mind or configs[0].panel_mind or "off"
    args.keep_sounds = args.keep_sounds or configs[0].keep_sounds
    args.no_house_scan = args.no_house_scan or not configs[0].panorama
    if not configs[0].share_images:
        if args.proactive_vision:
            raise ConfigError("The owner turned image sharing off. Drop --proactive-vision.")
        args.vision = "off"
    if not args.mute:
        from ..realtime import create_provider, require_proactive_video

        for cfg in configs:
            transport = args.transport or cfg.realtime_transport
            if transport == "websocket":
                require_websockets_connect()
            probe = create_provider(
                cfg,
                args.provider or cfg.realtime_provider,
                model=args.model or cfg.realtime_model,
                voice=args.voice or cfg.realtime_voice,
                vision=args.vision,
                telephone=True,
                transport=transport,
                speech_eagerness=args.speech_eagerness or "",
            )
            check_barge_in(probe, args.no_barge_in)
            if args.proactive_vision:
                if not cfg.share_images:
                    raise ConfigError("The owner turned image sharing off. Drop --proactive-vision.")
                require_proactive_video(probe)
    if args.mind == "off" and args.greet:
        raise ConfigError("--greet needs --mind: the inner mind looks for the person before the pet talks")
    if args.no_faces and args.open_on == "attention":
        raise ConfigError("--open-on attention needs faces (someone facing the camera): drop --no-faces or use --open-on voice")
    if args.proactive_vision or args.mind != "off":
        from ..pet.senses import require_vision

        require_vision()
    mind_brain = None
    if args.mind != "off":
        if args.mind == "chatgpt" and not args.no_house_scan and not args.no_faces:
            from ..models import model_path

            # The house scan counts the faces at each stop (to look again once they left).
            model_path("face-yunet")
        mind_brain = create_mind_brain(configs[0], args.mind, args.mind_model, args.mind_effort, args.mind_url, args.mind_fast)
    product = getattr(args, "product", None)
    serve = (product is not None and product.panel is not None) if args.panel is None else args.panel
    place = configs[0].place
    if serve and args.place is None and _place_cameras(place) > 1:
        raise ConfigError(
            f"The home panel switches every camera of the place {place!r}: run them together with "
            f"{cli_name()} live --place {place}{' --panel' if args.panel else ''}, or add --no-panel"
        )
    control = LiveControl(configs, mind_brain, args.keep_sounds)
    control.serve = serve
    server = None
    deadline = time.monotonic() + args.duration if args.duration is not None else None

    def remaining():
        return max(0, deadline - time.monotonic()) if deadline is not None else None

    with ExitStack() as lifetime:
        lifetime.callback(control.close)

        def serve():
            nonlocal server
            if control.serve and server is None:
                from ..panel.server import PanelServer

                server_config = dataclasses.replace(
                    configs[0],
                    keep_sounds=args.keep_sounds,
                    panorama=not args.no_house_scan,
                    share_images=args.vision != "off",
                    realtime_provider="" if args.mute else args.provider or configs[0].realtime_provider,
                )
                server = PanelServer(server_config, control, product=product)
                lifetime.callback(server.close)
                server.start()

        sleeper = MemorySleeper(
            configs[0],
            mind_brain if any(c.learn_from_talk for c in configs) else None,
            LANGUAGE_NAMES.get(configs[0].language, configs[0].language),
            print_jsonl,
        )
        sleeper.start()
        lifetime.callback(sleeper.join, SLEEP_JOIN_SECONDS)
        lifetime.callback(sleeper.stop)
        control.start()
        resumed = False
        while True:
            if control.timer_error:
                raise control.timer_error
            if control.mode == "privacy":
                with ExitStack() as privacy:
                    from ..body import body_lease

                    for cfg in configs:
                        privacy.enter_context(body_lease(cfg, speaker=False))
                    serve()
                    for cfg in configs:
                        if control.mode == "privacy":
                            _cover_camera(control, cfg, args, True)
                    while control.mode == "privacy" and remaining() != 0 and not control.timer_error:
                        time.sleep(min(0.2, remaining() or 0.2))
                if remaining() == 0:
                    return 0
                resumed = True
            if control.timer_error:
                raise control.timer_error
            with control.lock:
                control.restart_senses = False
                if control.mode == "privacy":
                    continue
            active_args = argparse.Namespace(**vars(args))
            active_args.duration = remaining()
            if active_args.duration == 0:
                return 0
            if resumed:
                active_args.arrival, active_args.greet = "none", False
            code = _awake(configs, active_args, mind_brain, control, serve, sleeper)
            if control.timer_error:
                raise control.timer_error
            if not control.restart_senses or code == 130 or remaining() == 0:
                return code
            resumed = True


def _place_cameras(place: str) -> int:
    """How many cameras the place has: its profiles, and the camera of the .env when it has a host."""
    count = sum(1 for name, profile in load_camera_profiles().items() if camera_place(name, profile) == place)
    return count + bool(camera_place("", {}) == place and Config.load("").host)


def _cover_camera(control, config, args, cover):
    """Release streaming before native privacy. Keep a mark so a later run can uncover its own lens."""
    from importlib.util import find_spec

    from ..hub import camera_name
    from ..places import mark_vision
    from ..ptz import create_ptz
    from ..tapo_native import native_client

    marker = paths.camera_runtime_file("panel-lens-covered", config.camera_profile)
    name = camera_name(config)
    if not cover:
        if marker.exists() and not args.dry_run_body:
            device = native_client(config, config.native_auth)
            device.setPrivacyMode(False)
            if device.getPrivacyMode().get("enabled") != "off":
                raise RuntimeError(f"The lens at {name} did not reopen")
            marker.unlink()
        control.covered[name] = False
        return
    mark_vision(config.camera_profile, "off")
    if args.dry_run_body:
        return
    from ..pet.engine import print_jsonl

    if not marker.exists():
        try:
            with create_ptz(config) as head:
                pan, _ = head.position()
                head.look_at(pan, -1.0, 0.5)
        except Exception as exc:
            print_jsonl({"type": "park_unavailable", "camera": name, "error": mask_secret(str(exc))})
    if not config.is_usb_camera and find_spec("pytapo") is not None:
        try:
            device = native_client(config, config.native_auth)
            device.setPrivacyMode(True)
            marker.touch()
            control.covered[name] = device.getPrivacyMode().get("enabled") == "on"
        except Exception as exc:
            print_jsonl({"type": "camera_privacy_unavailable", "camera": name, "error": mask_secret(str(exc))})


def _awake(configs, args, mind_brain, control, serve, sleeper):
    from ..hub import PlaceHub
    from ..live import print_record
    from ..pet.engine import print_jsonl
    from .pet import stop_on_signals

    hub = PlaceHub(configs[0].place, print_jsonl, tag=args.place is not None, learns=any(c.learn_from_talk for c in configs))
    hub.consolidating = control.consolidating
    cameras = [
        LiveCamera(camera, args, hub, mind_brain, [other.room for other in configs if other is not camera]) for camera in configs
    ]
    errors: List[BaseException] = []
    summary: Optional[Dict[str, Any]] = None
    with ExitStack() as stack:
        for camera in cameras:
            if control.senses_closed:
                return 0
            camera.control = control
            camera.open(stack)
        with control.lock:
            if control.senses_closed:
                return 0
            control.attach(cameras)
        stack.callback(control.detach)
        serve()
        main, others = cameras[0], cameras[1:]

        def stop_all() -> None:
            for camera in cameras:
                camera.engine.stop()

        def run_other(camera: LiveCamera, finished: threading.Event) -> None:
            try:
                camera.run(args.duration)
            except BaseException as exc:  # the whole place stops with it
                errors.append(exc)
            finally:
                stop_all()
                finished.set()

        finished = [threading.Event() for _ in others]
        threads = [
            threading.Thread(target=run_other, args=(camera, done), name=f"tapo-live-{camera.name}")
            for camera, done in zip(others, finished)
        ]
        try:
            for thread in threads:
                thread.start()
            # The first camera lives on the main thread: Ctrl-C reaches its pet engine.
            with stop_on_signals(_Engines([camera.engine for camera in cameras])):
                summary = main.run(args.duration)
        except BaseException as exc:
            errors.insert(0, exc)
        finally:
            # Every camera stops listening at once, then each one closes.
            stop_all()
            for done, thread in zip(finished, threads):
                if thread.ident is not None:
                    _wait_ignoring_ctrl_c(done)
            print_record(hub.log_for(None), "place_summary", place=hub.place, cameras=len(cameras), memory_nights=sleeper.nights)
        if errors:
            raise errors[0]
    assert summary is not None
    return 130 if summary["reason"] == "interrupted" else 0


def register(sub: Any) -> None:
    live_p = command(sub, "live", LIVE_HELP, cmd_live)
    live_p.add_argument("--panel", action=argparse.BooleanOptionalAction, default=None, help="Serve the local home panel.")
    live_p.add_argument(
        "--place",
        default=None,
        help="Run every camera of this place in one process (the camera of the .env and the profiles with this "
        "place): a voice that several of them hear is answered by the one that hears it best, a conversation "
        "follows its person from camera to camera, and the owner's conversations can see every camera of the place "
        "at once (look_everywhere). Without it, the selected camera.",
    )
    live_p.add_argument(
        "--provider",
        choices=list(REALTIME_PROVIDERS),
        default=None,
        help="Defaults to OPTICNERVE_REALTIME_PROVIDER, then gemini.",
    )
    live_p.add_argument(
        "--transport",
        choices=REALTIME_TRANSPORTS,
        default=None,
        help="Defaults to OPTICNERVE_REALTIME_TRANSPORT or websocket. WebRTC requires openai-live.",
    )
    live_p.add_argument(
        "--model", default=None, help="Provider model. Defaults to OPTICNERVE_REALTIME_MODEL, then the provider default."
    )
    live_p.add_argument(
        "--voice", default=None, help="Provider voice. Defaults to OPTICNERVE_REALTIME_VOICE, then the provider default."
    )
    live_p.add_argument(
        "--speech-eagerness",
        choices=REALTIME_SPEECH_EAGERNESS,
        default=None,
        help="GPT-Live reply timing during pauses (low, medium, high). Requires --provider openai-live.",
    )
    live_p.add_argument(
        "--vision",
        choices=["off", "on-demand"],
        default="on-demand",
        help="Initial voice image sharing. on-demand (default) sends a picture when a conversation opens and when the "
        "model looks again. off starts without pictures. Gemini Live and GPT-Live accept spoken changes for this run.",
    )
    add_audio_source_arg(live_p)
    add_proactive_vision_arg(live_p)
    add_audio_processing_args(live_p)
    add_video_source_arg(live_p)
    add_speaker_stream_arg(live_p)
    live_p.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_LIVE_IDLE_SECONDS,
        help=f"Seconds without anyone talking before a conversation ends and the pet takes over (default {DEFAULT_LIVE_IDLE_SECONDS:g}).",
    )
    live_p.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Limit of one conversation in minutes. Defaults to OPTICNERVE_REALTIME_MAX_MINUTES.",
    )
    live_p.add_argument(
        "--mute",
        action="store_true",
        help="No sound at all and no conversations, so no realtime key and no cost per minute: the camera speaker "
        "is never opened and the pet's sounds are left out. A voice for the pet (see --open-on) gets an answer of "
        "the head: it turns to whoever called it, nods and keeps them in view while they talk. With --mind the mind "
        "keeps watch as usual, silently.",
    )
    live_p.add_argument(
        "--discreet",
        action="store_true",
        help="The pet makes no sound of its own (no chirps, phrases or words from the pet or the inner mind, which "
        "never opens a conversation either) and still talks when someone talks to it. With --open-on name, for a "
        "film night: only its name gets an answer.",
    )
    live_p.add_argument(
        "--dry-run-body",
        action="store_true",
        help="The head never moves and the pet's own sounds are only logged; conversations still speak through the camera.",
    )
    live_p.add_argument(
        "--open-on",
        choices=list(OPEN_ON),
        default="attention",
        help="attention (default): a voice opens a conversation only when someone faces the camera or says the "
        "pet's name (needs a local STT); name: only its name does (needs a local STT; for a TV on, when people face "
        "the camera while the film talks); voice: any voice opens one.",
    )
    live_p.add_argument(
        "--no-faces",
        action="store_true",
        help="Skip face detection (YuNet): no 'face very close' reactions, no looking for or at faces.",
    )
    live_p.add_argument(
        "--keep-sounds",
        action="store_true",
        help=f"Keep a short recording of every loud noise (a few seconds before and after; never during a "
        f"conversation) in the bridge home house/sounds/ for {KEEP_DAYS} days, so the pet can play them when asked "
        f"('did anything happen tonight?'). See: {cli_name()} heard list.",
    )
    live_p.add_argument("--seed", type=int, default=None, help="Seed for the pet's behavior choices.")
    live_p.add_argument("--duration", type=float, default=None, help="Stop after this many seconds (default: run until Ctrl-C).")
    live_p.add_argument(
        "--arrive-after-minutes",
        type=float,
        default=DEFAULT_ARRIVE_MINUTES,
        help=f"Stillness before new activity counts as someone arriving (default {DEFAULT_ARRIVE_MINUTES:g}).",
    )
    live_p.add_argument(
        "--empty-after-minutes",
        type=float,
        default=DEFAULT_EMPTY_MINUTES,
        help=f"Minutes without activity before the room counts as empty (default {DEFAULT_EMPTY_MINUTES:g}).",
    )
    live_p.add_argument(
        "--quiet", action="store_true", help="Log only behaviors, actions, state changes, conversations and summaries."
    )
    live_p.add_argument(
        "--arrival",
        choices=list(ARRIVAL_MODES),
        default="ritual",
        help="On start: ritual (default; a magic sound and a stretch from end to end), subtle (the stretch, slow and "
        "silent) or none. During quiet hours a ritual is subtle.",
    )
    live_p.add_argument(
        "--mind",
        choices=["off", *MIND_BRAINS],
        default=None,
        help="Defaults to OPTICNERVE_MIND, then off. Choose off, chatgpt (your ChatGPT plan; sign in with 'chatgpt login'), ollama "
        "(OPTICNERVE_OLLAMA_URL) or openai (any OpenAI-compatible server: --mind-url and --mind-model; OPTICNERVE_MIND_API_KEY "
        "if it needs a key).",
    )
    live_p.add_argument(
        "--no-house-scan",
        action="store_true",
        help="Let the mind look around without saving or updating panorama pictures during this run.",
    )
    live_p.add_argument(
        "--mind-model",
        default=None,
        help=f"Inner-mind model (default {DEFAULT_CHATGPT_MODEL} for chatgpt, OPTICNERVE_OLLAMA_MODEL for ollama; "
        "required for openai).",
    )
    live_p.add_argument(
        "--mind-effort",
        choices=list(REASONING_EFFORTS),
        default=None,
        help=f"Reasoning effort for --mind chatgpt (default {DEFAULT_REASONING_EFFORT}) or openai (default: not sent).",
    )
    live_p.add_argument(
        "--mind-fast",
        action="store_true",
        help="--mind chatgpt in the plan's Fast mode (priority tier): quicker turns, and it uses the plan 2.5x faster.",
    )
    live_p.add_argument(
        "--mind-url",
        default=None,
        help="Server URL: Ollama for --mind ollama (default OPTICNERVE_OLLAMA_URL), or the /v1 URL for --mind openai.",
    )
    live_p.add_argument(
        "--greet",
        action="store_true",
        help="On start (after the arrival), look for someone around the room and open a conversation, speaking "
        "first; in the morning it tells the night too. Needs --mind; not during quiet hours.",
    )
    live_p.add_argument(
        "--mind-interval",
        type=float,
        default=DAY_INTERVAL_SECONDS,
        help=f"Seconds between inner-mind turns when nothing happens (default {DAY_INTERVAL_SECONDS:g}).",
    )
    live_p.add_argument(
        "--mind-night-interval",
        type=float,
        default=NIGHT_INTERVAL_SECONDS,
        help=f"The same during quiet hours (default {NIGHT_INTERVAL_SECONDS:g}).",
    )
