"""Home panel operations backed by the cameras and memory of one running place."""

from __future__ import annotations

import copy
import math
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import nullcontext
from datetime import date, datetime, timedelta
from functools import partial

from .. import alerts, memory
from ..errors import ConfigError
from ..games import GAMES
from ..games.live import Scoreboard, dance_track, options_for, play
from ..hub import ENV_CAMERA, camera_name
from ..mind.house import HouseDiary, zone_key, zone_of
from ..people import add_templates, find_person, load_people, person_id, save_person
from ..personas import active_persona, pet_name
from ..pet.hearing import SoundClips
from ..pet.pictures import jpeg
from ..places import mark_vision
from ..ptz import HeadMoving
from ..routine import Routine
from ..security import mask_secret
from ..talk import TalkMemory
from .control import PanelError

ANSWER_SECONDS = 30
# The owner's page asks for the enrollment's progress every second: without it, nobody is there to see who
# stands in front of the camera, and the camera stops looking.
ENROLL_WATCH_SECONDS = 5
KINDS = {"noise", "light", "dawn", "dark", "someone", "stranger", "mode", "game"}
EVENTS = {
    "loud_noise": ("noise", "A loud noise"),
    "dark": ("dark", "The room grew dark"),
    "light": ("light", "The room grew light"),
    "person_arrived": ("someone", "Someone came into view"),
}
ALERT_TEXT = {
    "en": {
        "stranger": "I see someone I don't know",
        "noise": "I heard a loud noise",
        "light": "A light came on",
    },
    "es": {
        "stranger": "Veo a alguien que no conozco",
        "noise": "He oído un ruido fuerte",
        "light": "Se ha encendido una luz",
    },
}
# What _mode_note writes, read back so the page can say it in its own language.
MODE_NOTE = re.compile(r"(Companion|Guardian|Quiet|Privacy) mode \((.+)\)")


class LiveControl:
    def __init__(self, configs, brain, keep_sounds):
        self.config = configs[0]
        self.configs = {camera_name(c): c for c in configs}
        self.diaries = {k: HouseDiary(c.camera_profile, partial(self._notify, c)) for k, c in self.configs.items()}
        self.heard = {k: SoundClips(c.camera_profile) for k, c in self.configs.items()}
        self.keep_sounds = keep_sounds
        self.brain = brain
        self.learns = any(c.learn_from_talk for c in configs)
        self.consolidating = threading.Lock()
        self.persona = active_persona(self.config)
        self.pet_name = pet_name(self.config, self.persona)
        self.talk = TalkMemory.of(self.config)
        self.schedule = Routine(self.config)
        self.lock = threading.RLock()
        self.mode, self.by, self.person, self.next_change = self.schedule.current(self.config.now())
        self.cameras = {}
        self.covered = {k: False for k in self.configs}
        self.changed = threading.Event()
        self.closed = threading.Event()
        self.restart_senses = False
        self.timer_error = None
        self.timer = threading.Thread(target=self._clock, name="place-routine")
        self.workers = ThreadPoolExecutor(max_workers=len(configs) + 2, thread_name_prefix="home-panel")
        # Slow text and hearing providers cannot occupy the workers that steer the body.
        self.answers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="panel-answer")
        self.pending = set()
        # The cameras whose head the panel is turning, each with the wish that came while it turned.
        self.steering = {}
        self.score = None
        self.ended = 0.0
        self.music_tasks = {}
        self.cancel = threading.Event()
        self.job = None
        self.job_id = None
        self.job_seen = 0.0
        self.enrollment_revision = 0
        self.online_since = 0.0

    def _notify(self, config, kind, when):
        message = ALERT_TEXT[self.config.language].get(kind)
        if message:
            alerts.notify(config, kind, f"{message} ({config.room}, {when:%H:%M}).", self.mode == "guardian")

    @property
    def senses_closed(self):
        return self.restart_senses or self.mode == "privacy"

    def _close_remote_vision(self):
        for config in self.configs.values():
            mark_vision(config.camera_profile, "off")

    def start(self):
        if self.mode == "privacy":
            self._close_remote_vision()
        # A routine may have switched while this place was offline.
        diary = next(iter(self.diaries.values()))
        last = next((entry["text"] for entry in reversed(diary.entries()) if entry.get("kind") == "mode"), None)
        if last != self._mode_note():
            diary.append(self._mode_note(), self.config.now(), kind="mode")
        self.timer.start()

    def _mode_note(self):
        return f"{self.mode.capitalize()} mode ({self.person or self.by})"

    def close(self):
        self.closed.set()
        self.changed.set()
        self.cancel.set()
        if self.timer.ident is not None:
            self.timer.join()
        self.answers.shutdown(wait=True, cancel_futures=True)
        self.workers.shutdown(wait=True)

    def attach(self, cameras):
        with self.lock:
            self.cameras = {c.name: c for c in cameras}
            self.online_since = time.monotonic()
            for c in cameras:
                c.control = self
            if self.senses_closed:
                for c in cameras:
                    c.engine.stop()

    def detach(self):
        with self.lock:
            self.cameras = {}
            self.cancel.set()
            pending = list(self.pending)
        for future in pending:
            future.result()

    def _submit(self, run):
        def done(future):
            with self.lock:
                self.pending.discard(future)
                if error := future.exception():
                    self.timer_error = error
                    for camera in self.cameras.values():
                        camera.engine.stop()
                    self.changed.set()

        future = self.workers.submit(run)
        self.pending.add(future)
        future.add_done_callback(done)

    def _clock(self):
        try:
            while not self.closed.is_set():
                with self.lock:
                    self._refresh()
                    until = self.next_change and datetime.fromisoformat(self.next_change["at"])
                    delay = min(60, max(0.01, (until - self.config.now()).total_seconds())) if until else 60
                    self.changed.clear()
                self.changed.wait(delay)
        except Exception as exc:
            with self.lock:
                self.timer_error = exc
                for camera in self.cameras.values():
                    camera.engine.stop()
            self.changed.set()

    def _refresh(self):
        now = self.config.now()
        previous = self.mode, self.by, self.person
        self.mode, self.by, self.person, self.next_change = self.schedule.current(now)
        if previous == (self.mode, self.by, self.person):
            return
        if self.mode == "privacy":
            self.restart_senses = True
            self.cancel.set()
            self._close_remote_vision()
        for camera in self.cameras.values():
            camera.mode_changed(self.mode)
        diary = next(iter(self.diaries.values()))
        diary.append(self._mode_note(), now, kind="mode")
        self.changed.set()

    def _camera(self, name):
        if not isinstance(name, str) or name not in self.configs:
            raise PanelError("not_found", "Unknown camera.")
        if self.closed.is_set() or self.senses_closed or name not in self.cameras:
            raise PanelError("unavailable", "Camera unavailable.")
        camera = self.cameras[name]
        if not camera.ready.is_set():
            raise PanelError("unavailable", "The camera is starting.")
        return camera

    def playing(self):
        return self.score is not None and self.score.data["state"] != "ended"

    def _frame(self, camera):
        try:
            frames = camera.frames.recent(1.0)
        except (EOFError, RuntimeError):
            return None
        if frames and frames[-1][0] >= max(self.online_since, time.monotonic() - 1):
            return frames[-1][1]
        return None

    def frame(self, viewer, camera):
        with self.lock:
            frame = self._frame(self._camera(camera))
            if frame is None:
                raise PanelError("unavailable", "No current picture.")
            return jpeg(frame)

    def state(self, viewer):
        with self.lock:
            cameras = []
            for name, config in self.configs.items():
                c = self.cameras.get(name)
                online = bool(c and c.ready.is_set() and not self.senses_closed)
                picture = online and self._frame(c) is not None
                cameras.append(
                    dict(
                        name=name,
                        room=config.room,
                        online=online,
                        picture=picture,
                        can_move=online and not self.playing(),
                        camera_privacy=self.covered[name],
                    )
                )
            state = dict(
                place=self.config.place,
                now=self.config.now().isoformat(),
                pet_name=self.pet_name,
                language=self.config.language,
                mode=self.mode,
                mode_by=self.by,
                mode_person=self.person,
                next_change=self.next_change,
                away_until=self._away(),
                cameras=cameras,
                talking=bool(self.cameras and next(iter(self.cameras.values())).hub.arbiter.talking()),
                chat=self.brain is not None,
                game=self.game(viewer),
            )
        state["recent"] = self.day(viewer, self.config.now().date().isoformat())["entries"][-3:][::-1]
        return state

    def _away(self):
        return self.schedule.override["until"] if self.by == "away" else None

    def hold_mode(self, name, mode, until=None):
        with self.lock:
            self.schedule.hold(mode, "person", name, until, self.config.now())
            self._refresh()
            self.changed.set()

    def set_mode(self, viewer, mode, until=None):
        self.hold_mode(viewer.name, mode, until)
        return self.state(viewer)

    def routine(self, viewer):
        with self.lock:
            return {**copy.deepcopy(self.schedule.week), "away_until": self._away()}

    def set_routine(self, viewer, routine):
        with self.lock:
            self.schedule.replace(routine)
            self._refresh()
            self.changed.set()
            return self.routine(viewer)

    def set_away(self, viewer, until):
        with self.lock:
            if until is None:
                self.schedule.clear()
            else:
                self.schedule.hold("guardian", "away", None, until, self.config.now())
            self._refresh()
            self.changed.set()
        return self.state(viewer)

    def spots(self, viewer, camera):
        with self.lock:
            c = self._camera(camera)
            spots = [dict(id="preset/" + p["token"], name=p["name"] or p["token"], preset=True) for p in c.presets]
            spots.extend(dict(id="place/" + p["name"], name=p["label"], preset=False) for p in c.panorama.places())
            spots.extend(
                dict(id="zone/" + zone_key(*zone_of(p["pan"], p["tilt"])), name=p["note"], preset=False)
                for p in c.house_map.known()
                if p["note"]
            )
            return spots

    def save_spot(self, viewer, camera, name):
        if not viewer.owner:
            raise PanelError("not_allowed", "Only the owner can save a spot.")
        if not isinstance(name, str) or not name.strip() or not name.strip().isprintable():
            raise PanelError("invalid", "Give the spot a name.")
        name = name.strip()

        def save(c):
            if any((p["name"] or p["token"]).casefold() == name.casefold() for p in c.presets):
                raise PanelError("invalid", "A spot already has that name.")
            token = c.body.ptz.save_preset(name)
            c.presets = [*c.presets, {"token": token, "name": name}]
            return self.spots(viewer, camera)

        return self._steer(camera, save, edit_preset=True)

    def delete_spot(self, viewer, camera, spot):
        if not viewer.owner:
            raise PanelError("not_allowed", "Only the owner can remove a spot.")

        def remove(c):
            preset = next((p for p in c.presets if "preset/" + p["token"] == spot), None)
            if preset is None:
                raise PanelError("not_found", "Choose a saved camera spot.")
            c.body.ptz.remove_preset(preset["token"])
            c.presets = [p for p in c.presets if p is not preset]
            return self.spots(viewer, camera)

        return self._steer(camera, remove, edit_preset=True)

    def _steer(self, camera, action, *, edit_preset=False):
        reply = Future() if edit_preset else None
        with self.lock:
            c = self._camera(camera)
            if self.playing():
                raise PanelError("busy", "A game is using the head.")
            if edit_preset:
                if c.config.is_usb_camera:
                    raise PanelError("unavailable", "This camera cannot save spots.")
                if camera in self.steering or c.body.moving():
                    raise PanelError("busy", "The head is moving.")
            if camera in self.steering:
                # A joystick held down asks again before the head got there: its latest wish wins.
                self.steering[camera] = action
                return
            self.steering[camera] = None

            def steer():
                wish = action
                while wish is not None:
                    result = error = None
                    try:
                        with c.engine.steered(), c.gaze.hold() if c.gaze else nullcontext():
                            with self.lock:
                                self._camera(camera)
                            if edit_preset and wish is action:
                                # A preset may have been renamed or removed in the camera's app.
                                presets = c.body.ptz.presets()
                                with self.lock:
                                    self._camera(camera)
                                    c.presets = presets
                            result = wish(c)
                    except HeadMoving as exc:
                        error = PanelError("busy", str(exc))
                    except PanelError as exc:
                        error = exc
                    except Exception as exc:
                        c.log({"type": "panel_move_error", "error": mask_secret(str(exc), c.config.secret_values())})
                        error = PanelError("unavailable", "The camera could not complete the request.")
                    with self.lock:
                        wish = self.steering.pop(camera)
                        if wish is not None:
                            self.steering[camera] = None
                        if reply is not None and not reply.done():
                            if error:
                                reply.set_exception(error)
                            else:
                                reply.set_result(result)

            self._submit(steer)
        if reply is not None:
            return reply.result()

    def move(self, viewer, camera, pan, tilt):
        if any(type(n) not in (float, int) or not math.isfinite(n) or abs(n) > 1 for n in (pan, tilt)):
            raise PanelError("invalid", "Pan and tilt must be in -1..1.")

        def nudge(c):
            x, y = c.body.position()
            c.body.look_at(max(-1, min(1, x - c.camera.left_pan_limit * pan * 0.10)), max(-1, min(1, y + tilt * 0.10)))

        self._steer(camera, nudge)

    def go_to_spot(self, viewer, camera, spot):
        if spot not in [p["id"] for p in self.spots(viewer, camera)]:
            raise PanelError("not_found", "Unknown spot.")
        kind, name = spot.split("/", 1)

        def turn(c):
            if kind == "preset":
                c.body.ptz.goto_preset(name)
            else:
                place = (
                    c.panorama.place(name)
                    if kind == "place"
                    else next((p for p in c.house_map.known() if zone_key(*zone_of(p["pan"], p["tilt"])) == name), None)
                )
                if place is None:
                    raise PanelError("not_found", "The spot has changed.")
                c.body.look_at(place["pan"], place["tilt"])

        self._steer(camera, turn)

    def consolidate(self, log):
        from ..live import print_record
        from ..realtime.tools import LANGUAGE_NAMES

        started = time.monotonic()
        try:
            state = self.talk.consolidate(
                self.brain,
                LANGUAGE_NAMES.get(self.config.language, self.config.language),
                memory.Learning(self.config.place, self.learns),
            )
        except Exception as exc:
            print_record(log, "talk_memory_error", error=mask_secret(str(exc))[:300] or type(exc).__name__)
            return
        if state is not None:
            topic = state["topic"]
            print_record(
                log,
                "talk_memory",
                seconds=round(time.monotonic() - started, 2),
                topic=topic and topic["title"],
                summary_chars=len(state["summary"]),
                through=state["consolidated_through"],
                learned=state.get("learned"),
            )

    def _finish_chat(self):
        from ..pet.engine import print_jsonl

        try:
            self.consolidate(print_jsonl)
        finally:
            self.consolidating.release()

    def _answer(self, function, *args):
        with self.lock:
            if self.closed.is_set():
                raise PanelError("unavailable", "The place is closing.")
            future = self.answers.submit(function, *args)
        try:
            return future.result(timeout=ANSWER_SECONDS)
        except (FutureTimeout, CancelledError) as exc:
            future.cancel()
            raise PanelError("unavailable", "The provider did not answer in time.") from exc

    def chat(self, viewer, text):
        if self.brain is None:
            raise PanelError("unavailable", "This place has no text brain.")
        if not isinstance(text, str) or not text.strip():
            raise PanelError("invalid", "Write a message first.")
        person = find_person(viewer.person_id)
        if not person.at_home(self.config.place):
            raise PanelError("not_allowed")
        from ..realtime.tools import LANGUAGE_NAMES

        language = LANGUAGE_NAMES.get(self.config.language, self.config.language)
        audience = memory.Audience(self.config.place, self.config.camera_profile, (person,))
        instructions = "\n\n".join(
            filter(
                None,
                (
                    self.persona.prompt(self.config.language, self.pet_name),
                    self.config.product_instructions,
                    f"You are writing to {person.name} in your home panel. Reply in {language}.",
                    memory.memory_block(audience),
                    self.talk.context(hear=lambda pid: viewer.owner or pid == person.id),
                ),
            )
        )
        start = self.config.now().isoformat()
        reply = self._answer(self.brain.think, instructions, text)
        if not isinstance(reply, str) or not reply.strip():
            raise RuntimeError("The text brain returned an empty reply")
        from ..people import changing

        with changing():
            if not memory.enrolled(person.id):
                raise PanelError("not_allowed", "The paired person was removed.")
            self.talk.add(
                str(uuid.uuid4()),
                [(start, "user", text), (self.config.now().isoformat(), "assistant", reply)],
                speaker=person.id,
                learn=memory.learns(self.config, audience),
            )
        with self.lock:
            if not self.closed.is_set() and self.consolidating.acquire(blocking=False):
                self.workers.submit(self._finish_chat)
        return {"reply": reply}

    def transcribe(self, viewer, audio, content_type):
        return self._answer(self._transcribe, audio, content_type)

    def _transcribe(self, audio, content_type):
        from ..live import pcm_wav
        from ..stt import resolve_optional_stt_url, stt_backend_is_configured, stt_transcribe_once, temporary_wav

        with self.lock:
            if self.mode == "privacy":
                raise PanelError("unavailable", "The pet's ears are closed.")
            transcriber = next((c.transcribe for c in self.cameras.values() if c.transcribe), None)
        backend = self.config.stt_backend
        url = resolve_optional_stt_url(self.config, None)
        if transcriber is None and not stt_backend_is_configured(self.config, backend, url):
            raise PanelError("unavailable", "No speech recognition is configured.")
        formats = {"audio/webm": "matroska", "audio/ogg": "ogg", "audio/mp4": "mov", "audio/wav": "wav"}
        fmt = formats.get(content_type.partition(";")[0].lower().strip())
        if not fmt or not audio or len(audio) > 2 * 1024 * 1024:
            raise PanelError("invalid", "Send a short WebM, Ogg, MP4 or WAV recording.")
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-f",
                fmt,
                "-i",
                "pipe:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            input=audio,
            capture_output=True,
            timeout=15,
        )
        if result.returncode or not result.stdout:
            raise PanelError("invalid", "Unable to decode this recording.")
        if self.senses_closed:
            raise PanelError("unavailable", "The pet's ears are closed.")
        if transcriber is not None:
            return {"text": transcriber(result.stdout, 16000)}
        with temporary_wav("panel-") as path:
            pcm_wav(result.stdout, 16000, path)
            text = stt_transcribe_once(self.config, backend, path, self.config.language, url)
        return {"text": text}

    def _entries(self, viewer, day=None):
        entries, summaries = [], {}
        night = {}
        quiet = self.config.quiet_hours
        now = self.config.now()

        def overnight(at, text):
            if quiet is None:
                return
            local = datetime.fromisoformat(at).astimezone(self.config.time_zone)
            start, end = quiet
            minute = local.hour * 60 + local.minute
            if (minute - start) % 1440 >= ((end - start) % 1440 or 1440):
                return
            morning = local.date() + timedelta(days=int(start >= end and minute >= start))
            if morning > now.date() or (morning == now.date() and now.hour * 60 + now.minute < end):
                return
            key = morning.isoformat()
            if day is None or day == key:
                night.setdefault(key, []).append((local.timestamp(), f"{local:%H:%M} {text}"))

        def add(at, kind, text, camera, clip=None):
            if day is None or at[:10] == day:
                entry = dict(at=at, kind=kind, text=text, camera=camera, clip=clip)
                if kind == "mode" and (note := MODE_NOTE.fullmatch(text)):
                    entry.update(mode=note[1].lower(), by=note[2])
                elif kind == "game" and (game := text.partition(":")[0]) in GAMES:
                    entry["game"] = game
                entries.append(entry)

        for name, diary in self.diaries.items():
            for row in diary.entries():
                kind, at, text = row["kind"], row["at"], row["text"]
                if kind == "morning":
                    if text.startswith("told the night: "):
                        summaries.setdefault(at[:10], []).append(text.removeprefix("told the night: "))
                elif kind in KINDS or kind == "presence":
                    add(at, "someone" if kind == "presence" else kind, text, name)
                    if kind not in ("game", "mode"):
                        overnight(at, text)
            if viewer.owner and self.keep_sounds:
                for row in self.heard[name].entries():
                    add(row["at"], "clip", "Recorded loud sound", name, name + "/" + row["id"])
        for morning, notes in night.items():
            summaries.setdefault(morning, [line for _, line in sorted(notes)[-5:]])
        if day is not None:
            for row in self.talk.panel_lines(viewer.person_id, viewer.owner, day):
                add(row["at"], "conversation", row["text"], row["camera"] or ENV_CAMERA)
        entries.sort(key=lambda e: datetime.fromisoformat(e["at"]).timestamp())
        return entries, summaries

    def day(self, viewer, day):
        try:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError()
        except (ValueError, TypeError) as exc:
            raise PanelError("invalid", "Use a date in YYYY-MM-DD format.") from exc
        entries, summaries = self._entries(viewer, day)
        return dict(day=day, entries=entries, summary=" ".join(summaries.get(day, [])) or None)

    def days(self, viewer):
        entries, summaries = self._entries(viewer)
        return sorted(
            {row["at"][:10] for row in entries} | summaries.keys() | self.talk.panel_days(viewer.person_id, viewer.owner),
            reverse=True,
        )

    def clip(self, viewer, clip_id):
        if not viewer.owner or not self.keep_sounds:
            raise PanelError("not_allowed")
        name, _, key = str(clip_id).rpartition("/")
        if name in self.heard:
            clips = self.heard[name]
            for row in clips.entries():
                if row["id"] == key:
                    path = clips.path(row)
                    if path.parent == clips.folder and path.name == f"{key}-{row['kind']}.wav":
                        return path.read_bytes(), "audio/wav"
        raise PanelError("not_found")

    def games(self, viewer):
        return [{"id": game, "music": game == "statues"} for game in GAMES]

    def start_game(self, viewer, game, options):
        if not isinstance(options, dict):
            raise PanelError("invalid")
        return self.lend_game(game, options, voice=False)

    def lend_game(self, game, options, *, voice):
        with self.lock:
            name = options.get("camera", next(iter(self.configs)))
            camera = self._camera(name)
            if self.playing() or self.steering or (self.job and self.job["state"] == "looking"):
                raise PanelError("busy")
            settings, music = options_for(game, options, camera)
            self.score = Scoreboard(game, name, settings.rounds)
            self.cancel = threading.Event()
            for c in self.cameras.values():
                if not voice or c is not camera:
                    c.end_conversation(game if c is camera else None)
            self._submit(lambda: self._play(camera, game, settings, music))
            return self.game(None)

    def _play(self, camera, game, options, music):
        def update(event):
            with self.lock:
                self.score.update(event)
            camera.log(event)

        message = None
        try:
            if music == "generated":
                # Generation spends credits and may take time. Stop releases the body immediately;
                # a repeat request can use the same in-flight track or the generator's disk cache.
                key = (camera.config.elevenlabs_music_model_id, camera.config.elevenlabs_music_output_format)
                with self.lock:
                    future = self.music_tasks.get(key)
                    if future is None or future.done():
                        future = self.workers.submit(dance_track, camera.config)
                        self.music_tasks[key] = future
                while not future.done():
                    if self.cancel.wait(0.1):
                        return
                music = future.result()
            with camera.hands:
                if not self.cancel.is_set():
                    camera.engine.pause()
                    try:
                        result = play(camera, game, options, music, self.cancel, update)
                        if result.rounds_played and not camera.args.dry_run_body:
                            memory.count("game")
                    finally:
                        camera.engine.resume()
        except Exception as exc:
            message = mask_secret(str(exc))
            camera.log({"type": "game_error", "error": message})
        finally:
            with self.lock:
                board = self.score.data
                board["state"] = "ended"
                if message:
                    board["message"] = message
                    board["reason"] = board["reason"] or "failed"
                self.ended = time.monotonic()
                players = " / ".join(f"player {n}" for n in board["winners"])
                result = message or ("won at the lens" if board["lens"] else players and f"won by {players}")
                self.diaries[camera.name].append(f"{game}: {result or 'ended without a winner'}", self.config.now(), kind="game")

    def game(self, viewer):
        with self.lock:
            if self.score and (self.playing() or time.monotonic() - self.ended < 60):
                return copy.deepcopy(self.score.data)
            return None

    def stop_game(self, viewer):
        with self.lock:
            self.cancel.set()
            if self.playing():
                c = self.cameras.get(self.score.data["camera"])
                if c and c.voice is not None:
                    c.voice.interrupt()
            return self.game(viewer)

    def start_enrollment(self, viewer, name, role, camera):
        if not viewer.owner:
            raise PanelError("not_allowed")
        if not isinstance(name, str) or role not in ("owner", "member"):
            raise PanelError("invalid")
        try:
            pid = person_id(name)
        except ConfigError as exc:
            raise PanelError("invalid", str(exc)) from exc
        with self.lock:
            c = self._camera(camera)
            if c.args.no_faces:
                raise PanelError("unavailable", "Face detection is disabled.")
            if self.playing() or (self.job and self.job["state"] == "looking"):
                raise PanelError("busy")
            people = load_people()
            existing = next((p for p in people if p.id == pid), None)
            first_face = bool(
                existing and existing.role == role and not existing.templates and existing.at_home(self.config.place)
            )
            if not first_face and any(p.id == pid or (role == "owner" and p.role == "owner") for p in people):
                raise PanelError("invalid", "This person or owner already exists.")
            self.job_id = uuid.uuid4().hex
            self.job = dict(state="looking", progress=0.0, person_id=None, reason=None)
            self.job_seen = time.monotonic()
            self._submit(lambda: self._enroll(c, name, role, first_face))
            return {"job": self.job_id}

    def _enroll(self, camera, name, role, first_face):
        from ..commands.people import (
            ENROLL_CANDIDATES_PER_SAMPLE,
            ENROLL_SAMPLES,
            ENROLL_SECONDS,
            collect_face_samples,
            face_sample,
        )
        from ..models import model_path
        from ..pet.faces import FaceEmbedder, yunet_detector

        counter = 0

        def watched():
            if time.monotonic() - self.job_seen > ENROLL_WATCH_SECONDS:
                raise RuntimeError("The owner closed the enrollment")

        def next_frame():
            nonlocal counter
            with self.lock:
                watched()
                self._camera(camera.name)
                stream = camera.frames
            counter, ts, frame = stream.wait_for_new(counter, timeout=1.0)
            return ts, frame

        def progress(_):
            with self.lock:
                self.job["progress"] += 1 / (ENROLL_SAMPLES * ENROLL_CANDIDATES_PER_SAMPLE)

        try:
            detector, embedder = yunet_detector(), FaceEmbedder(model_path("face-arcface"))
        except ConfigError as exc:
            # Not the person's fault: the owner installs the face models on the computer.
            camera.log({"type": "enrollment_error", "error": mask_secret(str(exc))})
            with self.lock:
                self.job.update(state="failed", reason="models")
            return
        try:
            samples = collect_face_samples(
                next_frame,
                detector,
                face_sample(embedder),
                samples=ENROLL_SAMPLES,
                seconds=ENROLL_SECONDS,
                say=progress,
            )
            with self.lock:
                watched()
                self._camera(camera.name)
                person = (
                    add_templates(name, samples)
                    if first_face
                    else save_person(name, role, [self.config.place] if role == "member" else [], samples, self.config.now())
                )
                self.enrollment_revision += 1
                self.job.update(state="done", progress=1, person_id=person.id)
        except Exception as exc:
            message = mask_secret(str(exc))
            camera.log({"type": "enrollment_error", "error": message})
            reason = "failed"
            if "more than one face" in message:
                reason = "several_faces"
            elif "no face" in message:
                reason = "no_face"
            elif isinstance(exc, TimeoutError) or "face samples in" in message:
                reason = "timeout"
            with self.lock:
                self.job.update(state="failed", reason=reason)

    def enrollment(self, viewer, job):
        if not viewer.owner:
            raise PanelError("not_allowed")
        with self.lock:
            if not self.job or job != self.job_id:
                raise PanelError("not_found")
            self.job_seen = time.monotonic()
            return self.job.copy()
