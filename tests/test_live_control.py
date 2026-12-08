import subprocess
import threading
import time
import unittest
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from opticnerve.body import RecordingBody
from opticnerve.cli import build_parser
from opticnerve.commands.live import LiveCamera, cmd_live
from opticnerve.config import Config
from opticnerve.games.live import Scoreboard
from opticnerve.panel.control import PanelError, Viewer
from opticnerve.panel.live_control import LiveControl
from opticnerve.people import EMBEDDING_SIZE, save_person
from opticnerve.realtime.tools import build_tools

from .helpers import CAMERA_ENV, temp_home


class LiveControlTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home(CAMERA_ENV))
        self.config = Config.load("")
        self.brain = Mock()
        self.control = LiveControl([self.config], self.brain, True)
        self.addCleanup(self.control.close)
        self.owner = Viewer("kim", "Kim", "owner")
        self.member = Viewer("ana", "Ana", "member")

    def attach(self):
        camera = Mock(name="camera")
        camera.name = next(iter(self.control.configs))
        camera.config = self.config
        camera.args = SimpleNamespace(dry_run_body=True, no_faces=False)
        camera.muted = False
        camera.ready = threading.Event()
        camera.ready.set()
        camera.hands = threading.Lock()
        camera.hub.arbiter.talking.return_value = []
        camera.frames.recent.side_effect = lambda seconds: [(time.monotonic(), b"rgb")]
        self.control.attach([camera])
        return camera

    def test_frame_and_modes_for_every_view_and_no_stale_image(self):
        camera = self.attach()
        with patch("opticnerve.panel.live_control.jpeg", return_value=b"jpeg"):
            self.assertEqual(self.control.frame(self.owner, camera.name), b"jpeg")
        camera.frames.recent.side_effect = lambda seconds: []
        self.assertFalse(self.control.state(self.owner)["cameras"][0]["picture"])
        with self.assertRaises(PanelError):
            self.control.frame(self.owner, camera.name)
        state = self.control.set_mode(self.member, "privacy")
        self.assertEqual((state["mode"], state["mode_person"]), ("privacy", "Ana"))
        self.assertFalse(state["cameras"][0]["camera_privacy"])
        self.assertFalse(state["cameras"][0]["picture"])
        camera.mode_changed.assert_called_once_with("privacy")
        entry = self.control.day(self.owner, self.config.now().date().isoformat())["entries"][-1]
        self.assertEqual((entry["kind"], entry["mode"], entry["by"]), ("mode", "privacy", "Ana"))
        with self.assertRaises(PanelError):
            self.control.move(self.owner, camera.name, 1, 0)
        camera.body.frames.assert_not_called()

    def test_a_held_joystick_steers_to_its_latest_wish_instead_of_failing(self):
        from unittest.mock import MagicMock

        camera = self.attach()
        camera.engine = MagicMock()
        camera.gaze = None
        camera.camera = SimpleNamespace(left_pan_limit=1.0)
        camera.body.position.return_value = (0.0, 0.0)
        turning, arrive = threading.Event(), threading.Event()
        pans = []

        def look_at(pan, tilt):
            pans.append(round(pan, 2))
            turning.set()
            arrive.wait(2)

        camera.body.look_at.side_effect = look_at
        self.control.move(self.owner, camera.name, 1, 0)
        self.assertTrue(turning.wait(2))
        self.control.move(self.owner, camera.name, 0.5, 0)
        self.control.move(self.owner, camera.name, -1, 0)
        arrive.set()
        deadline = time.monotonic() + 2
        while self.control.steering and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(pans, [-0.1, 0.1])

    def test_owner_saves_revisits_and_removes_a_spot_on_the_dry_body(self):
        camera = self.attach()
        camera.body = RecordingBody(self.config, position=(0.4, -0.2), time_scale=0)
        camera.engine.steered.side_effect = nullcontext
        camera.gaze = None
        camera.panorama.places.return_value = [{"name": "door", "label": "Door"}]
        camera.house_map.known.return_value = [{"pan": 0, "tilt": 0, "note": "Window"}]
        saved = self.control.save_spot(self.owner, camera.name, "  Desk  ")
        preset, *mapped = saved
        self.assertEqual((preset["name"], preset["preset"]), ("Desk", True))
        self.assertEqual([row["preset"] for row in mapped], [False, False])
        with self.assertRaises(PanelError) as duplicate:
            self.control.save_spot(self.owner, camera.name, "desk")
        self.assertEqual(duplicate.exception.code, "invalid")
        camera.body.look_at(0, 0)
        self.control.go_to_spot(self.member, camera.name, preset["id"])
        with self.control.lock:
            pending = list(self.control.pending)
        for future in pending:
            future.result(timeout=2)
        self.assertEqual(camera.body.position(), (0.4, -0.2))
        with self.assertRaises(PanelError):
            self.control.delete_spot(self.owner, camera.name, mapped[0]["id"])
        self.assertEqual(self.control.delete_spot(self.owner, camera.name, preset["id"]), mapped)
        self.assertEqual(camera.body.ptz.presets(), [])

    def test_preset_edits_respect_owner_steering_game_and_privacy(self):
        camera = self.attach()
        camera.body.moving.return_value = False
        for edit, value in ((self.control.save_spot, "Desk"), (self.control.delete_spot, "preset/1")):
            with self.assertRaises(PanelError) as refused:
                edit(self.member, camera.name, value)
            self.assertEqual(refused.exception.code, "not_allowed")
        with self.assertRaises(PanelError) as empty:
            self.control.save_spot(self.owner, camera.name, " ")
        self.assertEqual(empty.exception.code, "invalid")
        camera.body.moving.return_value = True
        with self.assertRaises(PanelError) as moving:
            self.control.save_spot(self.owner, camera.name, "Desk")
        self.assertEqual(moving.exception.code, "busy")
        camera.body.moving.return_value = False
        self.control.score = Scoreboard("red-light", camera.name, 1)
        with self.assertRaises(PanelError) as playing:
            self.control.delete_spot(self.owner, camera.name, "preset/1")
        self.assertEqual(playing.exception.code, "busy")
        self.control.hold_mode("Kim", "privacy")
        with self.assertRaises(PanelError) as private:
            self.control.save_spot(self.owner, camera.name, "Desk")
        self.assertEqual(private.exception.code, "unavailable")
        camera.body.ptz.presets.assert_not_called()

    def test_diary_alerts_use_local_time_and_current_mode_without_diary_text_or_identities(self):
        from opticnerve.pet.faces import Presence

        config = replace(self.config, room="salón", language="es")
        control = LiveControl([config], None, False)
        self.addCleanup(control.close)
        control.serve = False
        camera = SimpleNamespace(config=config, control=control, name=".env", present_people=Mock())
        arrived = SimpleNamespace(kind="person_arrived")
        at = datetime.fromisoformat("2026-12-06T03:12:00-05:00")
        with patch("opticnerve.alerts.notify") as notify, patch.object(Config, "now", return_value=at):
            control.hold_mode("Kim", "companion")
            LiveCamera._record_event(camera, SimpleNamespace(kind="loud_noise"))
            control.hold_mode("Kim", "guardian")
            camera.present_people.return_value = Presence((self.owner,), 0)
            LiveCamera._record_event(camera, arrived)
            camera.present_people.return_value = Presence((), 1)
            LiveCamera._record_event(camera, arrived)
            control.diaries[camera.name].append("A lamp is still on by the door", at, kind="light")
        self.assertEqual(
            notify.call_args_list,
            [
                call(config, "noise", "He oído un ruido fuerte (salón, 03:12).", False),
                call(config, "stranger", "Veo a alguien que no conozco (salón, 03:12).", True),
                call(config, "light", "Se ha encendido una luz (salón, 03:12).", True),
            ],
        )

    def test_live_uses_the_configured_mind_unless_the_flag_overrides_it(self):
        args = [
            "live",
            "--mute",
            "--dry-run-body",
            "--video-source",
            "loop-file:video.mp4",
            "--audio-source",
            "loop-file:audio.wav",
        ]
        with patch.dict("os.environ", {"OPTICNERVE_MIND": "ollama"}):
            config = Config.load("")
        parser = build_parser()
        with (
            patch("opticnerve.commands.live._awake", return_value=0) as awake,
            patch("opticnerve.pet.senses.require_vision"),
            patch("opticnerve.mind.brain.create_mind_brain") as create,
        ):
            self.assertEqual(cmd_live(config, parser.parse_args(args)), 0)
            self.assertEqual(create.call_args.args[1], "ollama")
            self.assertEqual(cmd_live(config, parser.parse_args([*args, "--mind", "off"])), 0)
            self.assertEqual(awake.call_args.args[1].mind, "off")
            create.assert_called_once()

    def test_quiet_keeps_an_existing_conversation_only_when_the_pet_was_called_by_name(self):
        from opticnerve.commands.live import LiveCamera
        from opticnerve.live import ConversationLoop

        loop = object.__new__(ConversationLoop)
        loop._session_lock = threading.Lock()
        loop._session = Mock(opened_because="name")
        camera = SimpleNamespace(muted=False, conversations=loop)
        LiveCamera.mode_changed(camera, "quiet")
        loop._session.request_stop.assert_not_called()
        loop._session.opened_because = "looking"
        LiveCamera.mode_changed(camera, "quiet")
        loop._session.request_stop.assert_called_once()

    def test_scoreboard_numbers_players_for_the_page_to_name(self):
        board = Scoreboard("statues", ".env", 2)
        board.update({"event": "players", "players": [{"player": 1}, {"player": 2}]})
        board.update({"event": "state", "state": "round", "round": 1})
        board.update({"event": "eliminated", "player": 1})
        board.update({"event": "winner", "reason": "last-standing"})
        self.assertEqual([(p["number"], p["out"]) for p in board.data["players"]], [(1, True), (2, False)])
        self.assertEqual((board.data["winners"], board.data["lens"]), ([2], False))
        empty = Scoreboard("red-light", ".env", 1)
        empty.update({"event": "no_players", "frames": 9})
        self.assertEqual(empty.data["reason"], "no_players")

    def test_written_exchange_and_timeline_use_the_paired_person(self):
        now = self.config.now()
        template = [[1.0] + [0.0] * (EMBEDDING_SIZE - 1)]
        save_person("Ana", "member", [self.config.place], template, now)
        self.control.talk.add("private", [(now.isoformat(), "user", "private line")], speaker="lee")
        self.brain.think.return_value = "Hello Ana"
        self.assertEqual(self.control.chat(self.member, "Hello pet"), {"reply": "Hello Ana"})
        self.assertNotIn("private line", self.brain.think.call_args_list[0].args[0])
        clip = self.control.heard[".env"].keep("loud_noise", bytes(1000), 16000, at=now, details={})
        day = now.date().isoformat()
        member = self.control.day(self.member, day)["entries"]
        self.assertEqual([r["text"] for r in member], ["Hello pet", "Hello Ana"])
        owner = self.control.day(self.owner, day)["entries"]
        self.assertIn("private line", [r["text"] for r in owner])
        self.assertEqual(self.control.days(self.member), [day])
        key = ".env/" + clip["id"]
        self.assertEqual(self.control.clip(self.owner, key)[1], "audio/wav")
        with self.assertRaises(PanelError):
            self.control.clip(self.member, key)
        self.control.keep_sounds = False
        with self.assertRaises(PanelError):
            self.control.clip(self.owner, key)
        self.control.brain = None
        self.assertFalse(self.control.state(self.member)["chat"])
        with self.assertRaises(PanelError):
            self.control.chat(self.member, "Hello")

    def test_a_slow_text_brain_returns_unavailable_and_does_not_save_a_late_reply(self):
        template = [[1.0] + [0.0] * (EMBEDDING_SIZE - 1)]
        save_person("Ana", "member", [self.config.place], template, self.config.now())
        release = threading.Event()
        self.brain.think.side_effect = lambda *_: release.wait(2) and "Late reply"
        try:
            with patch("opticnerve.panel.live_control.ANSWER_SECONDS", 0.02), self.assertRaises(PanelError) as failure:
                self.control.chat(self.member, "Are you there?")
            self.assertEqual(failure.exception.code, "unavailable")
        finally:
            release.set()
        self.assertEqual(self.control.days(self.member), [])

    def test_game_controller_only_reads_the_lent_stream_and_honors_stop(self):
        from opticnerve.games.live import options_for, play

        camera = self.attach()
        camera.body.frames.return_value = camera.frames
        cancel = threading.Event()

        def next_frame(counter, timeout):
            cancel.set()
            return 1, time.monotonic(), object()

        camera.frames.wait_for_new.side_effect = next_frame
        options, music = options_for("red-light", {}, camera)
        with patch("opticnerve.games.live.HogPersonDetector") as detector:
            detector.return_value.detect.return_value = []
            result = play(camera, "red-light", options, music, cancel, lambda row: None)
        self.assertTrue(result.interrupted)
        camera.body.frames.assert_called_once()
        camera.frames.wait_for_new.assert_called_once()
        camera.body.close.assert_not_called()

    def test_game_handoff_waits_for_voice_and_stop_returns_body(self):
        camera = self.attach()
        started = threading.Event()
        camera.hands.acquire()

        def play(c, game, options, music, cancel, update):
            self.assertIs(c, camera)
            update({"event": "state", "state": "round", "round": 1})
            started.set()
            cancel.wait(2)
            return SimpleNamespace(rounds_played=0)

        with patch("opticnerve.panel.live_control.play", side_effect=play):
            state = self.control.lend_game("red-light", {"camera": camera.name, "kids": True}, voice=True)
            self.assertEqual(state["state"], "starting")
            camera.engine.pause.assert_not_called()
            with self.assertRaises(PanelError):
                self.control.start_game(self.owner, "statues", {})
            camera.end_conversation.assert_not_called()
            camera.hands.release()
            self.assertTrue(started.wait(2))
            self.assertEqual(self.control.game(self.owner)["round"], 1)
            self.control.stop_game(self.owner)
            self.control.detach()
        camera.engine.resume.assert_called_once()
        self.assertEqual(self.control.game(self.owner)["state"], "ended")
        self.assertEqual(self.control.diaries[camera.name].entries()[-1]["kind"], "game")

    def test_browser_speech_uses_local_decoder_and_current_hearing(self):
        camera = self.attach()
        camera.transcribe.return_value = "hello"
        for fmt in ("webm", "ogg"):
            encoded = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "libopus",
                    "-threads",
                    "1",
                    "-f",
                    fmt,
                    "pipe:1",
                ],
                input=bytes(3200),
                capture_output=True,
                check=True,
            )
            self.assertEqual(self.control.transcribe(self.owner, encoded.stdout, "audio/" + fmt), {"text": "hello"})
            pcm, rate = camera.transcribe.call_args.args
            self.assertGreater(len(pcm), 1000)
            self.assertEqual(rate, 16000)
        self.control.set_mode(self.owner, "privacy")
        with self.assertRaises(PanelError):
            self.control.transcribe(self.owner, encoded.stdout, "audio/ogg")

    def test_enrollment_uses_existing_frames_and_adds_first_face_to_paired_owner(self):
        from opticnerve.people import find_person, panel_owner

        camera = self.attach()
        panel_owner("Kim", self.config.now())
        camera.frames.wait_for_new.return_value = (1, time.monotonic(), b"live")

        def collect(frame, detector, sample, *, samples, seconds, say):
            self.assertEqual(frame()[1], b"live")
            say("accepted")
            return [[1.0] + [0.0] * (EMBEDDING_SIZE - 1)]

        with (
            patch("opticnerve.commands.people.collect_face_samples", side_effect=collect),
            patch("opticnerve.pet.faces.yunet_detector"),
            patch("opticnerve.pet.faces.FaceEmbedder"),
            patch("opticnerve.models.model_path"),
        ):
            job = self.control.start_enrollment(self.owner, "Kim", "owner", camera.name)
            with self.control.lock:
                pending = list(self.control.pending)
            for future in pending:
                future.result(timeout=2)
        self.assertEqual(self.control.enrollment(self.owner, job["job"])["state"], "done")
        self.assertEqual(len(find_person("Kim").templates), 1)
        camera.body.frames.assert_not_called()
        with self.assertRaises(PanelError):
            self.control.enrollment(self.member, job["job"])

    def test_privacy_during_place_startup_prevents_opening_either_camera(self):
        from contextlib import contextmanager
        from dataclasses import replace

        from opticnerve import paths
        from opticnerve.commands.live import _awake
        from opticnerve.places import images_off

        configs = [self.config, replace(self.config, camera_profile="hall", room="hall")]
        control = LiveControl(configs, None, False)
        self.addCleanup(control.close)
        video, audio = paths.home() / "video.mp4", paths.home() / "audio.wav"
        video.touch()
        audio.touch()
        args = build_parser().parse_args(
            [
                "live",
                "--place",
                self.config.place,
                "--mute",
                "--no-faces",
                "--open-on",
                "voice",
                "--dry-run-body",
                "--video-source",
                f"loop-file:{video}",
                "--audio-source",
                f"loop-file:{audio}",
            ]
        )
        leases = []

        @contextmanager
        def lease(config, speaker):
            leases.append(config.camera_profile)
            control.hold_mode("Ana", "privacy")
            yield

        with (
            patch("opticnerve.body.body_lease", side_effect=lease),
            patch("opticnerve.commands.live._cover_camera") as lens,
            patch("opticnerve.body.AudioStream") as mic,
            patch("opticnerve.body.FrameStream") as frames,
        ):
            self.assertEqual(_awake(configs, args, None, control, Mock(), Mock()), 0)
        self.assertEqual(leases, [self.config.camera_profile])
        self.assertTrue(all(images_off(config.camera_profile) for config in configs))
        lens.assert_not_called()
        mic.assert_not_called()
        frames.assert_not_called()

    def test_lens_uses_native_confirmation_and_never_opens_a_stream(self):
        from opticnerve.commands.live import _cover_camera

        args = SimpleNamespace(dry_run_body=False)
        head = Mock()
        head.position.return_value = (0.25, 0.4)
        from contextlib import nullcontext

        with (
            patch("opticnerve.ptz.create_ptz", return_value=nullcontext(head)),
            patch("importlib.util.find_spec", return_value=True),
            patch("opticnerve.tapo_native.native_client") as client,
        ):
            device = client.return_value
            device.getPrivacyMode.side_effect = [{"enabled": "on"}, {"enabled": "off"}]
            _cover_camera(self.control, self.config, args, True)
            self.assertTrue(self.control.covered[".env"])
            head.look_at.assert_called_once_with(0.25, -1.0, 0.5)
            _cover_camera(self.control, self.config, args, False)
            self.assertFalse(self.control.covered[".env"])
            self.assertEqual([c.args[0] for c in device.setPrivacyMode.call_args_list], [True, False])

    def test_live_panel_on_loop_files_releases_sensors_in_privacy(self):
        import wave

        from opticnerve import paths
        from opticnerve.commands import live as command

        video, audio = paths.home() / "room.mp4", paths.home() / "silence.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=size=64x48:rate=5",
                "-t",
                "1",
                "-threads",
                "1",
                "-c:v",
                "mpeg4",
                str(video),
            ],
            check=True,
        )
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(32000))
        args = build_parser().parse_args(
            [
                "live",
                "--panel",
                "--mute",
                "--no-faces",
                "--open-on",
                "voice",
                "--dry-run-body",
                "--arrival",
                "none",
                "--duration",
                "8",
                "--video-source",
                f"loop-file:{video}",
                "--audio-source",
                f"loop-file:{audio}",
            ]
        )
        server = Mock()
        seen = []
        errors = []

        def panel_user():
            try:
                control = server.call_args.args[1]
                c = control.cameras[".env"]
                self.assertTrue(c.ready.wait(4))
                c.frames.wait_for_new(0, timeout=4)
                self.assertTrue(control.frame(self.owner, c.name).startswith(b"\xff\xd8"))
                self.assertIs(c.frames, c.body.frames())
                self.assertEqual(control.set_mode(self.owner, "guardian")["mode"], "guardian")
                seen.append(control.set_mode(self.owner, "privacy")["cameras"][0]["picture"])
            except BaseException as exc:
                errors.append(exc)

        user = threading.Thread(target=panel_user)
        server.return_value.start.side_effect = user.start
        cover = command._cover_camera

        def observe(control, cfg, run_args, private):
            cover(control, cfg, run_args, private)
            if private:
                seen.append(bool(control.cameras))
                control.set_mode(self.owner, "companion")
            elif seen:
                # End the second run after a short, real active interval.
                run_args.duration = 0.3

        with (
            patch("opticnerve.panel.server.PanelServer", server),
            patch.object(command, "_cover_camera", side_effect=observe),
        ):
            self.assertEqual(cmd_live(self.config, args), 0)
        user.join(2)
        if errors:
            raise errors[0]
        self.assertEqual(seen, [False, False])
        server.return_value.start.assert_called_once()
        server.return_value.close.assert_called_once()

    def test_a_saved_private_place_can_reopen_from_the_same_server(self):
        self.control.hold_mode("Kim", "privacy")
        args = build_parser().parse_args(
            [
                "live",
                "--mute",
                "--dry-run-body",
                "--video-source",
                "loop-file:video.mp4",
                "--audio-source",
                "loop-file:audio.wav",
                "--open-on",
                "voice",
            ]
        )
        args.product = SimpleNamespace(panel={"theme": {}})
        camera = Mock()
        camera.name = ".env"
        camera.run.return_value = {"reason": "duration"}
        server = Mock()

        def on_start():
            control = server.call_args.args[1]
            self.assertEqual(control.state(self.owner)["mode"], "privacy")
            self.assertFalse(control.cameras)
            control.set_mode(self.owner, "companion")

        server.return_value.start.side_effect = on_start
        with (
            patch("opticnerve.commands.live.LiveCamera", return_value=camera),
            patch("opticnerve.panel.server.PanelServer", server),
        ):
            self.assertEqual(cmd_live(self.config, args), 0)
        camera.run.assert_called_once()
        server.return_value.start.assert_called_once()
        server.return_value.close.assert_called_once()

    def test_panel_lifetime_and_standalone_voice_tool_catalog(self):
        server = Mock()
        args = build_parser().parse_args(
            [
                "live",
                "--panel",
                "--mute",
                "--dry-run-body",
                "--video-source",
                "loop-file:video.mp4",
                "--audio-source",
                "loop-file:audio.wav",
                "--open-on",
                "voice",
            ]
        )
        camera = Mock()
        camera.name = ".env"
        camera.run.side_effect = RuntimeError("camera stopped")
        with (
            patch("opticnerve.commands.live.LiveCamera", return_value=camera),
            patch("opticnerve.panel.server.PanelServer", server),
        ):
            with self.assertRaisesRegex(RuntimeError, "camera stopped"):
                cmd_live(self.config, args)
        server.return_value.start.assert_called_once()
        server.return_value.close.assert_called_once()
        self.assertNotIn("play_game", {t.name for t in build_tools(self.config, False)})
        self.assertIn("play_game", {t.name for t in build_tools(self.config, False, games=True)})
