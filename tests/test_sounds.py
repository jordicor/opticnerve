import contextlib
import hashlib
import io
import math
import os
import sys
import unittest
import wave
from array import array
from typing import Dict, List, Tuple
from unittest.mock import patch

from opticnerve import sounds
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.personas import list_personas, load_persona

from .helpers import temp_home

try:
    import numpy
except ImportError:  # numpy is an optional extra; the spectral test is skipped without it
    numpy = None

REQUIRED_SOUNDS = (
    "chirp",
    "hello",
    "bye",
    "happy",
    "excited",
    "curious",
    "shy",
    "sad",
    "yawn",
    "surprised",
    "confused",
    "grumble",
    "hmph",
    "thinking",
    "relieved",
    "love",
    "giggle",
    "sneeze",
    "listening",
    "ack",
    "error",
    "shutter",
    "tick",
    "go",
    "freeze",
    "caught",
    "win",
    "snore",
    "wake",
)
LONG_SOUNDS = {"yawn", "snore", "arrive"}
# Representative sample rendered across extreme pitch/speed seeds, covering every synthesis path and bound:
# shortest duration (ack), knock+noise (shutter), voiced+ADSR noise (sneeze), lowest pure-voiced pitch with
# tremolo/breath (grumble), steady voiced contour for pitch/speed checks (thinking), and long all-primitives
# high-pitch overlap with back() (arrive).
EXTREME_SOUNDS = ("ack", "arrive", "grumble", "shutter", "sneeze", "thinking")
DEFAULT_SEED = "kawaii:mochi"
SAMPLE_RATE = 16000
PEAK_LIMIT = int(32767 * 10 ** (-2 / 20))


def decode(data: bytes) -> List[float]:
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, SAMPLE_RATE)
        pcm = array("h")
        pcm.frombytes(wav.readframes(wav.getnframes()))
    if sys.byteorder == "big":
        pcm.byteswap()
    return [value / 32768.0 for value in pcm]


def estimate_pitch(samples: List[float], start: int, end: int) -> float:
    """Autocorrelation pitch (280-2600 Hz): first strong peak, refined with parabolic interpolation."""
    segment = samples[start:end]
    scores: Dict[int, float] = {}
    for lag in range(SAMPLE_RATE // 2600, SAMPLE_RATE // 280 + 2):
        head, tail = segment[:-lag], segment[lag:]
        energy = math.sqrt(sum(x * x for x in head) * sum(y * y for y in tail)) or 1.0
        scores[lag] = sum(x * y for x, y in zip(head, tail)) / energy
    best = max(scores.values())
    lags = sorted(scores)
    for lag in lags[1:-1]:
        left, middle, right = scores[lag - 1], scores[lag], scores[lag + 1]
        if middle >= 0.9 * best and middle >= left and middle >= right:
            denominator = left - 2 * middle + right
            offset = 0.5 * (left - right) / denominator if denominator else 0.0
            return SAMPLE_RATE / (lag + offset)
    raise AssertionError("no pitch found")


def voiced_regions(samples: List[float], frame: int = 32) -> List[Tuple[int, int]]:
    """(start, end) sample ranges whose frame RMS is above 5% of the loudest frame."""
    levels = [math.sqrt(sum(x * x for x in samples[i : i + frame]) / frame) for i in range(0, len(samples) - frame, frame)]
    threshold = 0.05 * max(levels)
    regions: List[Tuple[int, int]] = []
    start = None
    for index, level in enumerate(levels + [0.0]):
        if level > threshold and start is None:
            start = index
        elif level <= threshold and start is not None:
            regions.append((start * frame, index * frame))
            start = None
    return regions


def final_syllable_trend(samples: List[float]) -> float:
    """Semitones from the early part to the late part of the last voiced syllable."""
    start, end = voiced_regions(samples)[-1]
    span = end - start
    early = estimate_pitch(samples, start + int(0.25 * span), start + int(0.5 * span))
    late = estimate_pitch(samples, start + int(0.7 * span), start + int(0.95 * span))
    return 12 * math.log2(late / early)


def median_pitch(samples: List[float]) -> float:
    window = 480
    pitches = []
    for start, end in voiced_regions(samples):
        for offset in range(start, end - window, window // 2):
            pitches.append(estimate_pitch(samples, offset, offset + window))
    pitches.sort()
    return pitches[len(pitches) // 2]


def rms(samples: List[float]) -> float:
    return math.sqrt(sum(x * x for x in samples) / len(samples))


def extreme_seeds() -> List[str]:
    """The highest/lowest and fastest/slowest voices among many candidate pets."""
    candidates = [f"candidate:{index}" for index in range(200)]
    voices = {seed: sounds.voice_from_seed(seed) for seed in candidates}
    return sorted(
        {
            max(candidates, key=lambda seed: voices[seed].semitones),
            min(candidates, key=lambda seed: voices[seed].semitones),
            max(candidates, key=lambda seed: voices[seed].speed),
            min(candidates, key=lambda seed: voices[seed].speed),
        }
    )


class SoundCatalogTests(unittest.TestCase):
    def test_required_sounds_exist(self):
        for name in REQUIRED_SOUNDS:
            self.assertIn(name, sounds.SOUND_NAMES)
            self.assertTrue(sounds.sound_description(name))

    def test_every_persona_sound_exists(self):
        with temp_home():
            for item in list_personas():
                for emotion in load_persona(item["name"]).emotions.values():
                    self.assertIn(emotion.sound, sounds.SOUND_NAMES, f"{item['name']}:{emotion.name}")

    def test_unknown_sound_lists_available_names(self):
        with self.assertRaisesRegex(ConfigError, "Unknown sound: meow. Available: chirp"):
            sounds.render_sound("meow", DEFAULT_SEED)


class RenderedSoundTests(unittest.TestCase):
    rendered: Dict[Tuple[str, str], bytes] = {}
    extreme: List[str] = []

    @classmethod
    def setUpClass(cls):
        cls.extreme = extreme_seeds()
        cls.rendered = {(DEFAULT_SEED, name): sounds.render_sound(name, DEFAULT_SEED) for name in sounds.SOUND_NAMES}
        for seed in cls.extreme:
            for name in EXTREME_SOUNDS:
                cls.rendered[(seed, name)] = sounds.render_sound(name, seed)

    def test_every_sound_is_a_valid_camera_friendly_wav(self):
        for (seed, name), data in self.rendered.items():
            with self.subTest(seed=seed, sound=name):
                samples = decode(data)
                duration = len(samples) / SAMPLE_RATE
                self.assertGreaterEqual(duration, 0.15)
                self.assertLessEqual(duration, 2.5 if name in LONG_SOUNDS else 1.6)
                peak = max(abs(x) for x in samples) * 32768
                self.assertLessEqual(peak, PEAK_LIMIT)
                self.assertGreater(peak, 32767 * 10 ** (-4 / 20))
                self.assertGreater(rms(samples), 0.01)
                # Soft edges: no click at the very first or last sample.
                self.assertLess(abs(samples[0]), 0.01)
                self.assertLess(abs(samples[-1]), 0.01)

    def test_render_is_deterministic(self):
        for name in ("happy", "sneeze", "shutter", "snore"):
            self.assertEqual(sounds.render_sound(name, DEFAULT_SEED), self.rendered[(DEFAULT_SEED, name)])

    def test_different_seeds_give_different_sounds(self):
        other = self.extreme[0]
        for name in EXTREME_SOUNDS:
            self.assertNotEqual(self.rendered[(DEFAULT_SEED, name)], self.rendered[(other, name)], name)

    def test_seed_shifts_pitch_and_speed_within_bounds(self):
        voices = [sounds.voice_from_seed(f"candidate:{index}") for index in range(200)]
        semitones = [voice.semitones for voice in voices]
        speeds = [voice.speed for voice in voices]
        self.assertTrue(all(-4.0 <= value <= 4.0 for value in semitones))
        self.assertTrue(all(0.9 <= value <= 1.1 for value in speeds))
        self.assertGreater(max(semitones) - min(semitones), 6.0)
        self.assertGreater(max(speeds) - min(speeds), 0.15)

    def test_higher_voice_is_audibly_higher(self):
        voices = {seed: sounds.voice_from_seed(seed) for seed in self.extreme}
        high = max(self.extreme, key=lambda seed: voices[seed].semitones)
        low = min(self.extreme, key=lambda seed: voices[seed].semitones)
        high_pitch = median_pitch(decode(self.rendered[(high, "thinking")]))
        low_pitch = median_pitch(decode(self.rendered[(low, "thinking")]))
        expected = 2 ** ((voices[high].semitones - voices[low].semitones) / 12)
        self.assertAlmostEqual(high_pitch / low_pitch, expected, delta=0.08 * expected)
        fast = max(self.extreme, key=lambda seed: voices[seed].speed)
        slow = min(self.extreme, key=lambda seed: voices[seed].speed)
        fast_body = len(decode(self.rendered[(fast, "thinking")])) / SAMPLE_RATE - sounds.TAIL_SECONDS
        slow_body = len(decode(self.rendered[(slow, "thinking")])) / SAMPLE_RATE - sounds.TAIL_SECONDS
        expected_ratio = voices[fast].speed / voices[slow].speed
        self.assertAlmostEqual(slow_body / fast_body, expected_ratio, delta=0.02 * expected_ratio)

    @unittest.skipIf(numpy is None, "numpy is not installed")
    def test_energy_stays_in_the_camera_speaker_band(self):
        for (seed, name), data in self.rendered.items():
            samples = numpy.array(decode(data))
            power = numpy.abs(numpy.fft.rfft(samples)) ** 2
            freqs = numpy.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)
            in_band = power[(freqs >= 250) & (freqs <= 3600)].sum() / power.sum()
            self.assertGreaterEqual(in_band, 0.85, f"{seed}:{name} has {in_band:.2%} in band")


class BabbleTests(unittest.TestCase):
    def test_empty_or_punctuation_only_text_fails(self):
        for text in ("", "   \n", "...", "¿?"):
            with self.assertRaises(ConfigError):
                sounds.render_babble(text, DEFAULT_SEED)

    def test_babble_is_deterministic_and_valid(self):
        data = sounds.render_babble("Hi! I am Mochi.", DEFAULT_SEED)
        self.assertEqual(data, sounds.render_babble("Hi! I am Mochi.", DEFAULT_SEED))
        self.assertNotEqual(data, sounds.render_babble("Hi! I am Mochi.", "buddy:pip"))
        samples = decode(data)
        self.assertLessEqual(max(abs(x) for x in samples) * 32768, PEAK_LIMIT)
        self.assertGreater(len(samples) / SAMPLE_RATE, 0.4)

    def test_long_text_is_capped_and_ends_softly(self):
        text = "Once upon a time a tiny creature lived inside a camera and talked about everything it saw. " * 6
        samples = decode(sounds.render_babble(text, DEFAULT_SEED))
        duration = len(samples) / SAMPLE_RATE
        self.assertLessEqual(duration, sounds.MAX_BABBLE_SECONDS)
        self.assertGreater(duration, sounds.MAX_BABBLE_SECONDS - 0.5)
        self.assertLess(rms(samples[-SAMPLE_RATE // 50 :]), 0.01)

    def test_question_rises_and_statement_falls(self):
        for seed in (DEFAULT_SEED, "buddy:pip"):
            with self.subTest(seed=seed):
                question = final_syllable_trend(decode(sounds.render_babble("hola amigo?", seed)))
                statement = final_syllable_trend(decode(sounds.render_babble("hola amigo.", seed)))
                self.assertGreater(question, 2.0)
                self.assertLess(statement, -1.5)

    def test_spanish_opening_question_mark_and_accents(self):
        reference = sounds.render_babble("Que tal, senorita?", DEFAULT_SEED)
        self.assertEqual(sounds.render_babble("¿Qué tal, señorita", DEFAULT_SEED), reference)
        self.assertGreater(final_syllable_trend(decode(reference)), 2.0)

    def test_exclamation_is_higher_and_louder(self):
        exclaim = median_pitch(decode(sounds.render_babble("hola amigo!", DEFAULT_SEED)))
        statement = median_pitch(decode(sounds.render_babble("hola amigo.", DEFAULT_SEED)))
        self.assertGreater(exclaim / statement, 2 ** (1.5 / 12))
        mixed = decode(sounds.render_babble("hola amigo. hola amigo!", DEFAULT_SEED))
        regions = voiced_regions(mixed)
        # The sentence pause is the longest silence; compare the voiced parts on each side of it.
        split = max(range(1, len(regions)), key=lambda index: regions[index][0] - regions[index - 1][1])
        calm = [x for start, end in regions[:split] for x in mixed[start:end]]
        loud = [x for start, end in regions[split:] for x in mixed[start:end]]
        self.assertGreater(rms(loud), 1.1 * rms(calm))


class SoundCacheTests(unittest.TestCase):
    def test_sound_path_renders_once_under_the_bridge_home(self):
        with temp_home() as home:
            config = Config.load()
            seed = sounds.voice_seed(config)
            self.assertEqual(seed, "kawaii:mochi")
            path = sounds.sound_path(config, "ack")
            expected_dir = home / "sounds" / hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
            self.assertEqual(path, expected_dir / "ack.wav")
            self.assertEqual(path.read_bytes(), sounds.render_sound("ack", seed))
            with patch("opticnerve.sounds.render_sound", side_effect=AssertionError("re-rendered")):
                self.assertEqual(sounds.sound_path(config, "ack"), path)
            with self.assertRaisesRegex(ConfigError, "Unknown sound"):
                sounds.sound_path(config, "meow")

    def test_babble_path_is_keyed_by_text(self):
        with temp_home() as home:
            config = Config.load()
            path = sounds.babble_path(config, "  hello there  ")
            digest = hashlib.sha1("hello there".encode("utf-8")).hexdigest()[:16]
            self.assertEqual(path, sounds.sound_dir(config) / f"babble-{digest}.wav")
            self.assertIn(home, path.parents)
            self.assertAlmostEqual(sounds.wav_duration_seconds(path), len(decode(path.read_bytes())) / SAMPLE_RATE)
            with self.assertRaises(ConfigError):
                sounds.babble_path(config, " ")

    def test_old_babble_files_are_pruned(self):
        with temp_home():
            config = Config.load()
            with patch("opticnerve.sounds.BABBLE_CACHE_LIMIT", 2):
                first = sounds.babble_path(config, "one")
                second = sounds.babble_path(config, "two")
                os.utime(first, (1_000_000, 1_000_000))
                os.utime(second, (2_000_000, 2_000_000))
                third = sounds.babble_path(config, "three")
            self.assertFalse(first.exists())
            self.assertTrue(second.exists())
            self.assertTrue(third.exists())

    def test_each_pet_gets_its_own_voice(self):
        with temp_home({"OPTICNERVE_PET_NAME": "Bolita"}):
            bolita = Config.load()
            self.assertEqual(sounds.voice_seed(bolita), "kawaii:bolita")
            bolita_dir = sounds.sound_dir(bolita)
        with temp_home({"OPTICNERVE_PERSONA": "buddy"}):
            pip = Config.load()
            self.assertEqual(sounds.voice_seed(pip), "buddy:pip")
            self.assertNotEqual(sounds.sound_dir(pip).name, bolita_dir.name)

    def test_play_sound_sends_the_cached_wav_to_go2rtc(self):
        with temp_home():
            config = Config.load()
            with patch("opticnerve.sounds.send_audio_go2rtc", return_value={"ok": True}) as send:
                result = sounds.play_sound(config, "happy", "cam_speaker")
            path = sounds.sound_path(config, "happy")
            send.assert_called_once_with(config, str(path), "cam_speaker")
            self.assertEqual(result["sound"], "happy")
            self.assertEqual(result["audio"], str(path))
            self.assertEqual(result["go2rtc"], {"ok": True})
            self.assertAlmostEqual(result["duration"], sounds.wav_duration_seconds(path), delta=0.001)


class SoundCliTests(unittest.TestCase):
    def run_cli(self, *argv: str) -> Tuple[int, str]:
        from opticnerve import cli

        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(list(argv))
        return code, output.getvalue()

    def test_sound_and_babble_commands_without_sending(self):
        with temp_home() as home:
            with patch("opticnerve.sounds.send_audio_go2rtc") as send:
                code, output = self.run_cli("sound", "chirp", "--no-send")
                self.assertEqual(code, 0)
                self.assertIn("chirp.wav", output)
                code, output = self.run_cli("babble", "¿Hola?", "--no-send")
                self.assertEqual(code, 0)
                self.assertIn("babble-", output)
                self.assertEqual(self.run_cli("sound", "meow", "--no-send")[0], 2)
            send.assert_not_called()
            self.assertTrue(any((home / "sounds").rglob("chirp.wav")))

    def test_sound_build_and_list_cover_every_sound(self):
        subset = {name: sounds._SOUNDS[name] for name in ("chirp", "ack")}
        with (
            temp_home(),
            patch("opticnerve.sounds.SOUND_NAMES", tuple(subset)),
            patch("opticnerve.sounds._SOUNDS", subset),
        ):
            code, output = self.run_cli("sound-build")
            self.assertEqual(code, 0)
            self.assertEqual(output.count(".wav"), 2)
            code, output = self.run_cli("sound-list")
            self.assertEqual(code, 0)
            for name in subset:
                self.assertIn(f'"name": "{name}"', output)


if __name__ == "__main__":
    unittest.main()
