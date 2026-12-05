import time
import unittest
from pathlib import Path
from unittest.mock import patch

from opticnerve.brains import aurvek
from opticnerve.brains.aurvek import AurvekError
from opticnerve.config import Config
from opticnerve.speaker import SpeakerPacer

from .helpers import CAMERA_ENV, temp_home

AURVEK_ENV = {**CAMERA_ENV, "AURVEK_BASE_URL": "http://127.0.0.1:7789", "AURVEK_DEVICE_TOKEN": "avd_test-token"}
# read_snapshot_image only trusts the JPEG magic bytes, so a tiny fake frame is enough.
TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00tapo-test-frame\xff\xd9"
ACCEPTED = {"success": True, "conversation_id": 7, "reply": "", "actions": []}


def write_jpeg(config, out, stream, video_source=None):
    Path(out).write_bytes(TINY_JPEG)
    return Path(out)


class AurvekBrainTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.home = self.enterContext(temp_home(AURVEK_ENV))
        self.config = Config.load()
        self.capture = self.enterContext(patch.object(aurvek, "snapshot", side_effect=write_jpeg))
        self.cache = self.home / "runtime" / "aurvek-snapshots"

    def cached_photos(self):
        return sorted(self.cache.glob("*.jpg"))

    def actions(self, actions, speaker=None):
        return aurvek.execute_aurvek_actions(
            self.config,
            actions,
            parent_message_id="tapo-parent",
            voice=None,
            stream_name=None,
            rtsp_stream=None,
            video_source=None,
            no_speak=False,
            dry_run=False,
            skip_physical=False,
            speaker=speaker or SpeakerPacer(margin_seconds=0.0),
        )

    def snapshots(self, message_id):
        return aurvek.build_aurvek_snapshots(
            self.config,
            include_snapshot=True,
            snapshot_files=None,
            stream=None,
            video_source=None,
            capture_message_id=message_id,
        )

    def test_a_capture_is_kept_for_a_retry_and_deleted_once_aurvek_accepts_it(self):
        with patch.object(aurvek, "aurvek_post_message", side_effect=AurvekError("request_failed", "timeout")):
            with self.assertRaises(AurvekError):
                aurvek.aurvek_send_text(self.config, "look", message_id="tapo-msg-1", snapshots=self.snapshots("tapo-msg-1"))
        self.assertEqual(len(self.cached_photos()), 1)
        with patch.object(aurvek, "aurvek_post_message", return_value=ACCEPTED):
            # The retry sends the same image again, without a new capture.
            aurvek.aurvek_send_text(self.config, "look", message_id="tapo-msg-1", snapshots=self.snapshots("tapo-msg-1"))
        self.assertEqual(self.capture.call_count, 1)
        self.assertEqual(self.cached_photos(), [])

    def test_snapshot_actions_leave_no_photos_behind(self):
        with patch.object(aurvek, "aurvek_post_message", return_value=ACCEPTED) as post:
            results = self.actions([{"type": "snapshot", "reason": "what is that?"}, {"type": "snapshot"}])
        self.assertEqual([result["status"] for result in results], ["done", "done"])
        self.assertEqual(len(post.call_args_list[0].kwargs["snapshots"]), 1)
        self.assertEqual(self.cached_photos(), [])

    def test_spoken_actions_do_not_cut_each_other_off(self):
        started = []

        def speak(config, text, voice, stream_name):
            started.append(time.monotonic())
            return {"speech": "babble", "audio": f"{text}.wav", "go2rtc": {}}

        with (
            patch.object(aurvek, "speak_text", side_effect=speak),
            patch.object(aurvek, "audio_duration_seconds", return_value=0.3),
        ):
            results = self.actions([{"type": "speak", "text": "Hi!"}, {"type": "speak", "text": "Look at this"}])
        self.assertEqual([result["status"] for result in results], ["done", "done"])
        # go2rtc replaces the playing clip on every POST: the second line starts after the first one.
        self.assertGreaterEqual(started[1] - started[0], 0.25)

    def test_a_turn_tells_the_daemon_how_long_the_speaker_stays_busy(self):
        speaker = SpeakerPacer(margin_seconds=0.0)
        reply = {**ACCEPTED, "reply": "Hello!"}
        with (
            patch.object(aurvek, "aurvek_post_message", return_value=reply),
            patch.object(aurvek, "speak_text", return_value={"speech": "babble", "audio": "hello.wav", "go2rtc": {}}),
            patch.object(aurvek, "audio_duration_seconds", return_value=2.0),
        ):
            result = aurvek.aurvek_converse(
                self.config,
                "hi",
                message_id="tapo-msg-2",
                voice=None,
                stream_name=None,
                rtsp_stream=None,
                video_source=None,
                no_speak=False,
                dry_run=False,
                speaker=speaker,
            )
        self.assertTrue(result["spoke"])
        self.assertGreater(speaker.remaining(), 1.5)


if __name__ == "__main__":
    unittest.main()
