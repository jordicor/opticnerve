"""Procedural pet sounds and creature babble: cute audio with zero API keys.

Everything is synthesized with the standard library: additive voiced tones with pitch
glides, vibrato and two-formant vowel coloring, plus filtered noise for breath, sneezes
and clicks. Output is 16-bit mono 16 kHz WAV, band-limited to what the camera speaker
reproduces (the Tapo backchannel is PCMA/8000, i.e. telephone band).

Each pet has its own voice: a seed built from the persona and the pet's name shifts the
base pitch, tempo and timbre, so two pets sound like different creatures while every
render of one sound for one pet is identical (and cached under the bridge home).
"""

from __future__ import annotations

import hashlib
import io
import math
import random
import re
import sys
import unicodedata
import wave
from array import array
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from . import paths
from .config import Config
from .errors import ConfigError
from .files import write_atomic
from .personas import active_persona, pet_name
from .speaker import send_audio_go2rtc

SAMPLE_RATE = 16000
TWO_PI = 2.0 * math.pi
BASE_HZ = 660.0
PEAK_DBFS = -3.0
HIGHPASS_HZ = 250.0
LOWPASS_HZ = 3600.0
# Harmonics fade out between these two frequencies, so nothing is synthesized above the band.
HARMONIC_FADE_HZ = 3300.0
HARMONIC_CEILING_HZ = 3700.0
# Two cascaded biquads with these Q values form a 4th-order Butterworth filter.
BUTTERWORTH4_Q = (0.5412, 1.3066)
BLOCK = 32
NOISE_RMS = 0.35
DRIFT_SEMITONES = 0.12
TAIL_SECONDS = 0.04
MAX_BABBLE_SECONDS = 6.0
BABBLE_CACHE_LIMIT = 300
SOUNDS_DIR = "sounds"

# Two resonances per vowel, scaled up from human values for a small creature's vocal tract.
VOWEL_FORMANTS: Dict[str, Tuple[float, float]] = {
    "a": (1100.0, 1750.0),
    "e": (720.0, 2350.0),
    "i": (480.0, 2900.0),
    "o": (760.0, 1250.0),
    "u": (520.0, 1050.0),
}

Contour = Union[float, Sequence[Tuple[float, float]]]


@dataclass(frozen=True)
class Voice:
    """Per-pet voice derived from the seed: pitch offset, speed, harmonic amplitudes (timbre),
    vowel formant scale and vibrato rate."""

    semitones: float
    speed: float
    harmonics: Tuple[float, ...]
    formant_shift: float
    vibrato_rate: float

    @property
    def pitch(self) -> float:
        return 2.0 ** (self.semitones / 12.0)

    @property
    def tempo(self) -> float:
        return 1.0 / self.speed


def _rng(*parts: str) -> random.Random:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def voice_from_seed(seed: str) -> Voice:
    rng = _rng(seed, "voice")
    semitones = rng.uniform(-4.0, 4.0)
    speed = rng.uniform(0.9, 1.1)
    rolloff = 1.9 - 0.9 * rng.random()
    even = rng.uniform(0.5, 1.0)
    harmonics = tuple((1.0 if k % 2 else even) * k**-rolloff for k in range(1, 9))
    return Voice(
        semitones=semitones,
        speed=speed,
        harmonics=harmonics,
        formant_shift=rng.uniform(0.92, 1.1),
        vibrato_rate=rng.uniform(5.2, 6.8),
    )


def voice_seed(config: Config) -> str:
    """Stable identity of this pet's voice: the persona plus the pet's name."""
    persona = active_persona(config)
    return f"{config.persona}:{pet_name(config, persona).strip().casefold()}"


# ---------------------------------------------------------------------------
# DSP primitives


def _samples(seconds: float) -> int:
    return max(1, int(round(seconds * SAMPLE_RATE)))


def _biquad_coefficients(kind: str, freq: float, q: float) -> Tuple[float, float, float, float, float]:
    """RBJ cookbook biquad, normalized so a0 == 1."""
    w0 = TWO_PI * freq / SAMPLE_RATE
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    if kind == "lowpass":
        b0, b1, b2 = (1.0 - cos_w0) / 2.0, 1.0 - cos_w0, (1.0 - cos_w0) / 2.0
    elif kind == "highpass":
        b0, b1, b2 = (1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0
    elif kind == "bandpass":
        b0, b1, b2 = alpha, 0.0, -alpha
    else:
        raise ValueError(f"Unknown biquad kind: {kind}")
    a0 = 1.0 + alpha
    return b0 / a0, b1 / a0, b2 / a0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0


def _filter(samples: Sequence[float], kind: str, freq: float, q: float) -> List[float]:
    b0, b1, b2, a1, a2 = _biquad_coefficients(kind, freq, q)
    x1 = x2 = y1 = y2 = 0.0
    out = [0.0] * len(samples)
    for i, x in enumerate(samples):
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, x, y1, y
        out[i] = y
    return out


def _band_noise(rng: random.Random, n: int, center: float, center_end: float, q: float) -> List[float]:
    """White noise through a band-pass whose center glides exponentially; RMS-normalized."""
    out = [0.0] * n
    x1 = x2 = y1 = y2 = 0.0
    ratio = center_end / center
    for start in range(0, n, BLOCK):
        b0, b1, b2, a1, a2 = _biquad_coefficients("bandpass", center * ratio ** (start / n), q)
        for i in range(start, min(start + BLOCK, n)):
            x = rng.uniform(-1.0, 1.0)
            y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2, x1, y2, y1 = x1, x, y1, y
            out[i] = y
    rms = math.sqrt(sum(y * y for y in out) / n)
    scale = NOISE_RMS / rms if rms > 0.0 else 0.0
    return [y * scale for y in out]


def _adsr(n: int, attack: float, decay: float, sustain: float, release: float) -> List[float]:
    """Raised-cosine attack and release (no clicks) around a linear decay to the sustain level."""
    a, d, r = _samples(attack), int(round(decay * SAMPLE_RATE)), _samples(release)
    if a + d + r > n:
        scale = n / float(a + d + r)
        a, d, r = max(1, int(a * scale)), int(d * scale), max(1, int(r * scale))
    env = [0.0] * n
    release_start = n - r
    for i in range(n):
        if i < a:
            level = 0.5 - 0.5 * math.cos(math.pi * i / a)
        elif i < a + d:
            level = 1.0 - (1.0 - sustain) * (i - a) / d
        else:
            level = sustain if d else 1.0
        if i >= release_start:
            level *= 0.5 + 0.5 * math.cos(math.pi * (i - release_start + 1) / r)
        env[i] = level
    return env


def _as_contour(contour: Contour) -> List[Tuple[float, float]]:
    if isinstance(contour, (int, float)):
        return [(0.0, float(contour)), (1.0, float(contour))]
    return [(float(t), float(v)) for t, v in contour]


def _contour_at(contour: List[Tuple[float, float]], frac: float) -> float:
    if frac <= contour[0][0]:
        return contour[0][1]
    for (t0, v0), (t1, v1) in zip(contour, contour[1:]):
        if frac <= t1:
            x = (frac - t0) / (t1 - t0) if t1 > t0 else 1.0
            # Smoothstep: glides ease in and out like a real voice (portamento).
            return v0 + (v1 - v0) * x * x * (3.0 - 2.0 * x)
    return contour[-1][1]


def _formants_at(vowels: str, frac: float, shift: float) -> Tuple[float, float]:
    if len(vowels) == 1:
        f1, f2 = VOWEL_FORMANTS[vowels]
        return f1 * shift, f2 * shift
    position = frac * (len(vowels) - 1)
    index = min(int(position), len(vowels) - 2)
    x = position - index
    a1, a2 = VOWEL_FORMANTS[vowels[index]]
    b1, b2 = VOWEL_FORMANTS[vowels[index + 1]]
    return (a1 + (b1 - a1) * x) * shift, (a2 + (b2 - a2) * x) * shift


def _formant_gain(freq: float, f1: float, f2: float) -> float:
    if freq >= HARMONIC_CEILING_HZ:
        return 0.0
    gain = 0.3 + 1.0 / (1.0 + ((freq - f1) / 250.0) ** 2) + 0.8 / (1.0 + ((freq - f2) / 350.0) ** 2)
    if freq > HARMONIC_FADE_HZ:
        gain *= (HARMONIC_CEILING_HZ - freq) / (HARMONIC_CEILING_HZ - HARMONIC_FADE_HZ)
    return gain


def _voiced(
    voice: Voice,
    rng: random.Random,
    seconds: float,
    contour: Contour,
    vowels: str = "a",
    *,
    vibrato: float = 0.0,
    vibrato_rate: float = 0.0,
    attack: float = 0.012,
    decay: float = 0.0,
    sustain: float = 1.0,
    release: float = 0.05,
    amp: float = 1.0,
    tremolo: float = 0.0,
    tremolo_rate: float = 0.0,
    breath: float = 0.0,
    tilt: float = 0.0,
) -> List[float]:
    """One voiced note: additive harmonics colored by two vowel formants, following a pitch contour.

    The contour is in semitones relative to the voice's base pitch; vibrato (semitones) fades in
    over the first quarter of the note; tilt > 0 darkens the timbre, < 0 brightens it.
    A slow random pitch drift keeps sustained notes from sounding like a test tone.
    """
    points = _as_contour(contour)
    n = _samples(seconds)
    env = _adsr(n, attack, decay, sustain, release)
    base = BASE_HZ * voice.pitch
    rate = vibrato_rate or voice.vibrato_rate
    drift_rate, drift_phase = rng.uniform(1.5, 3.0), rng.uniform(0.0, TWO_PI)
    harmonics = [h * k**-tilt for k, h in enumerate(voice.harmonics, 1)]
    step = TWO_PI / SAMPLE_RATE
    out = [0.0] * n
    phase = 0.0
    for start in range(0, n, BLOCK):
        f1, f2 = _formants_at(vowels, start / n, voice.formant_shift)
        block_f0 = base * 2.0 ** (_contour_at(points, start / n) / 12.0)
        raw = [(k, h * _formant_gain(k * block_f0, f1, f2)) for k, h in enumerate(harmonics, 1)]
        total = sum(w for _, w in raw)
        weights = [(k, w / total) for k, w in raw if w > 0.0] if total > 0.0 else []
        for i in range(start, min(start + BLOCK, n)):
            frac = i / n
            t = i / SAMPLE_RATE
            semitones = _contour_at(points, frac) + DRIFT_SEMITONES * math.sin(TWO_PI * drift_rate * t + drift_phase)
            if vibrato:
                semitones += vibrato * min(1.0, frac * 4.0) * math.sin(TWO_PI * rate * t)
            phase = (phase + step * base * 2.0 ** (semitones / 12.0)) % TWO_PI
            value = 0.0
            for k, w in weights:
                value += w * math.sin(k * phase)
            if tremolo:
                value *= 1.0 - tremolo * 0.5 * (1.0 + math.sin(TWO_PI * tremolo_rate * t))
            out[i] = value * env[i] * amp
    if breath:
        noise = _band_noise(rng, n, 2000.0 * voice.formant_shift, 2000.0 * voice.formant_shift, 0.9)
        for i in range(n):
            out[i] += noise[i] * env[i] * amp * breath
    return out


def _noise(
    voice: Voice,
    rng: random.Random,
    seconds: float,
    center: float,
    *,
    center_end: Optional[float] = None,
    q: float = 1.2,
    attack: float = 0.01,
    decay: float = 0.0,
    sustain: float = 1.0,
    release: float = 0.04,
    amp: float = 0.6,
) -> List[float]:
    n = _samples(seconds)
    start = center * voice.formant_shift
    end = (center_end or center) * voice.formant_shift
    noise = _band_noise(rng, n, start, end, q)
    env = _adsr(n, attack, decay, sustain, release)
    return [x * e * amp for x, e in zip(noise, env)]


def _knock(
    voice: Voice,
    rng: random.Random,
    seconds: float,
    semitones: float,
    *,
    decay: float = 0.02,
    overtone: float = 2.76,
    amp: float = 1.0,
) -> List[float]:
    """Wood-block style click: a damped partial pair plus a tiny noise transient."""
    n = _samples(seconds)
    freq = BASE_HZ * voice.pitch * 2.0 ** (semitones / 12.0)
    attack = _samples(0.001)
    transient = _band_noise(rng, min(n, _samples(0.004)), 3000.0, 3000.0, 1.0)
    out = [0.0] * n
    for i in range(n):
        t = i / SAMPLE_RATE
        ramp = min(1.0, i / attack)
        value = math.sin(TWO_PI * freq * t) * math.exp(-t / decay)
        value += 0.45 * math.sin(TWO_PI * freq * overtone * t) * math.exp(-t / (decay * 0.6))
        if i < len(transient):
            value += 0.5 * transient[i] * (1.0 - i / len(transient))
        out[i] = value * ramp * amp
    return out


def _mix_into(buffer: List[float], part: Sequence[float], offset: int) -> None:
    missing = offset + len(part) - len(buffer)
    if missing > 0:
        buffer.extend([0.0] * missing)
    for i, value in enumerate(part):
        buffer[offset + i] += value


class _Score:
    """A tiny sequencer: parts are placed at a cursor that advances by their tempo-scaled length."""

    def __init__(self, voice: Voice, rng: random.Random, tempo: Optional[float] = None) -> None:
        self.voice = voice
        self.rng = rng
        self.tempo = voice.tempo if tempo is None else tempo
        self.samples: List[float] = []
        self.cursor = 0

    def _place(self, part: List[float], advance: bool) -> "_Score":
        _mix_into(self.samples, part, self.cursor)
        if advance:
            self.cursor += len(part)
        return self

    def note(self, seconds: float, contour: Contour, vowels: str = "a", *, advance: bool = True, **shape: Any) -> "_Score":
        return self._place(_voiced(self.voice, self.rng, seconds * self.tempo, contour, vowels, **shape), advance)

    def noise(self, seconds: float, center: float, *, advance: bool = True, **shape: Any) -> "_Score":
        return self._place(_noise(self.voice, self.rng, seconds * self.tempo, center, **shape), advance)

    def knock(self, seconds: float, semitones: float, *, advance: bool = True, **shape: Any) -> "_Score":
        return self._place(_knock(self.voice, self.rng, seconds * self.tempo, semitones, **shape), advance)

    def rest(self, seconds: float) -> "_Score":
        self.cursor += _samples(seconds * self.tempo)
        return self

    def back(self, seconds: float) -> "_Score":
        self.cursor = max(0, self.cursor - _samples(seconds * self.tempo))
        return self

    def render(self) -> List[float]:
        if len(self.samples) < self.cursor:
            self.samples.extend([0.0] * (self.cursor - len(self.samples)))
        return self.samples


def _finish(samples: Sequence[float]) -> bytes:
    """Band-limit to the camera speaker, fade the edges, normalize to PEAK_DBFS, encode as WAV."""
    signal = list(samples) + [0.0] * _samples(TAIL_SECONDS)
    for q in BUTTERWORTH4_Q:
        signal = _filter(signal, "highpass", HIGHPASS_HZ, q)
    for q in BUTTERWORTH4_Q:
        signal = _filter(signal, "lowpass", LOWPASS_HZ, q)
    fade_in, fade_out = _samples(0.002), _samples(0.01)
    for i in range(fade_in):
        signal[i] *= i / fade_in
    for i in range(fade_out):
        signal[-1 - i] *= i / fade_out
    peak = max(abs(x) for x in signal)
    if peak <= 0.0:
        raise RuntimeError("Synthesized sound is silent")
    gain = 10.0 ** (PEAK_DBFS / 20.0) * 32767.0 / peak
    pcm = array("h", (int(round(x * gain)) for x in signal))
    if sys.byteorder == "big":
        pcm.byteswap()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Sound designs. Seconds are nominal (scaled by the voice tempo); pitches are semitones
# relative to the voice's base pitch. Keep fundamentals within -9..+17 semitones so they
# stay inside the speaker band for every voice.

SoundBuilder = Callable[[_Score], None]
_SOUNDS: Dict[str, Tuple[str, SoundBuilder]] = {}


def _sound(name: str, description: str) -> Callable[[SoundBuilder], SoundBuilder]:
    def register(builder: SoundBuilder) -> SoundBuilder:
        _SOUNDS[name] = (description, builder)
        return builder

    return register


@_sound("chirp", "Quick bright upward chirp.")
def _chirp(s: _Score) -> None:
    s.note(0.2, [(0, 2), (0.7, 11), (1, 10)], "ei", attack=0.006, release=0.06, vibrato=0.15)


@_sound("hello", "Friendly rising two-syllable greeting.")
def _hello(s: _Score) -> None:
    s.note(0.15, [(0, 1), (1, 5)], "e", attack=0.01, release=0.03)
    s.rest(0.03)
    s.note(0.32, [(0, 4), (0.45, 10), (1, 8)], "ao", vibrato=0.3, release=0.12)


@_sound("bye", "Soft descending two-note goodbye.")
def _bye(s: _Score) -> None:
    s.note(0.17, [(0, 7), (1, 6)], "ai", release=0.04)
    s.rest(0.06)
    s.note(0.36, [(0, 5), (0.5, 3.5), (1, -1)], "ai", vibrato=0.35, release=0.15)


@_sound("happy", "Bouncy ascending three-note trill.")
def _happy(s: _Score) -> None:
    s.note(0.1, [(0, -1.5), (0.3, 0), (1, 0.3)], "a", attack=0.006, release=0.03)
    s.rest(0.025)
    s.note(0.1, [(0, 2.5), (0.3, 4), (1, 4.3)], "a", attack=0.006, release=0.03)
    s.rest(0.025)
    s.note(0.18, [(0, 5.5), (0.3, 7), (1, 7.5)], "ia", attack=0.006, release=0.08, vibrato=0.4)


@_sound("excited", "Fast climbing trill ending in a happy squeal.")
def _excited(s: _Score) -> None:
    for semitones in (2, 6, 4, 9, 7, 12):
        s.note(0.065, [(0, semitones - 1), (0.4, semitones), (1, semitones)], "i", attack=0.004, release=0.02)
        s.rest(0.015)
    s.note(0.22, [(0, 12), (0.3, 16), (1, 15)], "ia", vibrato=0.6, vibrato_rate=9.0, release=0.08)


@_sound("curious", "Rising 'hmm?' with a question-like upturn.")
def _curious(s: _Score) -> None:
    s.note(0.48, [(0, -1), (0.4, 1), (0.62, 0.5), (1, 8)], "ue", attack=0.03, vibrato=0.15, release=0.06)


@_sound("shy", "Small breathy 'mm-hee' that trails off.")
def _shy(s: _Score) -> None:
    s.note(0.13, [(0, 5), (1, 7)], "i", amp=0.7, attack=0.03, release=0.04, tilt=0.6)
    s.rest(0.05)
    s.note(0.34, [(0, 8), (0.4, 9), (1, 4)], "iu", amp=0.6, attack=0.04, vibrato=0.4, release=0.14, breath=0.25, tilt=0.6)


@_sound("sad", "Slow descending glide with vibrato.")
def _sad(s: _Score) -> None:
    droop = [(0, 3), (0.25, 2.5), (1, -6)]
    s.note(1.05, droop, "ou", attack=0.07, vibrato=0.55, vibrato_rate=4.8, release=0.25, breath=0.04, tilt=0.3)


@_sound("yawn", "Breath in, slow rise and fall, sleepy 'mm'.")
def _yawn(s: _Score) -> None:
    s.noise(0.3, 1500, center_end=1900, attack=0.12, release=0.1, amp=0.35)
    s.rest(0.02)
    s.note(1.25, [(0, -2), (0.35, 6), (0.6, 5), (1, -5)], "aao", attack=0.15, vibrato=0.3, release=0.3, breath=0.35, tilt=0.2)
    s.note(0.28, [(0, -3), (1, -5)], "u", attack=0.03, release=0.12, amp=0.6)


@_sound("surprised", "Quick gasp and a high 'oh!'.")
def _surprised(s: _Score) -> None:
    s.noise(0.07, 2200, attack=0.01, release=0.03, amp=0.5)
    s.note(0.3, [(0, 4), (0.25, 13), (1, 11)], "o", attack=0.006, vibrato=0.4, release=0.1)


@_sound("confused", "Wobbly 'huh-uh?' that cannot decide where to go.")
def _confused(s: _Score) -> None:
    s.note(0.22, [(0, 3), (0.5, 0), (1, 2)], "e", release=0.04)
    s.rest(0.05)
    s.note(0.42, [(0, 0), (0.3, -1), (0.65, 3), (1, 1.5)], "ue", vibrato=0.6, vibrato_rate=7.0, release=0.1)


@_sound("grumble", "Low-ish wobbly growl.")
def _grumble(s: _Score) -> None:
    s.note(
        0.8,
        [(0, -6), (0.3, -8), (0.6, -6.5), (1, -9)],
        "o",
        attack=0.04,
        vibrato=0.8,
        vibrato_rate=4.5,
        tremolo=0.65,
        tremolo_rate=27.0,
        breath=0.08,
        release=0.15,
        tilt=-0.2,
    )


@_sound("hmph", "Quick descending two-tone puff.")
def _hmph(s: _Score) -> None:
    s.note(0.09, [(0, 3), (1, 2)], "u", attack=0.006, release=0.02)
    s.rest(0.02)
    s.note(0.17, [(0, -2), (1, -5)], "u", attack=0.006, release=0.06, breath=0.3)
    s.back(0.06)
    s.noise(0.14, 1500, center_end=900, attack=0.005, release=0.09, amp=0.6)


@_sound("thinking", "Wavering 'hmmm' and two little 'hm-hm' blips.")
def _thinking(s: _Score) -> None:
    wander = [(0, 0), (0.3, 1), (0.55, -0.5), (0.8, 1.5), (1, 0.5)]
    s.note(0.72, wander, "u", attack=0.05, vibrato=0.25, vibrato_rate=4.0, release=0.1, tilt=0.6)
    s.rest(0.07)
    s.note(0.08, 3, "u", attack=0.008, release=0.03, tilt=0.6)
    s.rest(0.05)
    s.note(0.09, 5, "u", attack=0.008, release=0.04, tilt=0.6)


@_sound("relieved", "Breathy 'phew' sigh.")
def _relieved(s: _Score) -> None:
    s.noise(0.45, 2300, center_end=1100, attack=0.01, release=0.2, amp=0.45, advance=False)
    s.note(0.6, [(0, 6), (0.3, 5), (1, -2)], "eu", attack=0.04, release=0.22, breath=0.4, tilt=0.4)
    s.note(0.16, [(0, -1), (1, -2)], "u", amp=0.5, attack=0.02, release=0.08, tilt=0.6)


@_sound("love", "Warm vibrato 'mmm-ah'.")
def _love(s: _Score) -> None:
    mmm_ah = [(0, 0), (0.33, 1), (0.45, 7), (1, 5)]
    s.note(0.9, mmm_ah, "uuaa", attack=0.06, vibrato=0.45, vibrato_rate=5.5, release=0.2, tilt=0.35)


@_sound("giggle", "Rapid alternating 'hee-hee' blips.")
def _giggle(s: _Score) -> None:
    for index in range(8):
        semitones = (9.0 if index % 2 == 0 else 5.0) - 0.4 * index
        s.note(0.045, [(0, semitones + 0.5), (1, semitones - 0.5)], "i", attack=0.004, release=0.015, breath=0.12)
        s.rest(0.03)


@_sound("sneeze", "Rising 'ah-ah' and a noisy 'CHOO'.")
def _sneeze(s: _Score) -> None:
    s.note(0.2, [(0, 0), (1, 3)], "a", attack=0.03, release=0.04, breath=0.2)
    s.rest(0.08)
    s.note(0.24, [(0, 3), (1, 8)], "a", attack=0.03, release=0.05, breath=0.25)
    s.rest(0.12)
    s.noise(0.3, 2700, center_end=1600, q=0.9, attack=0.004, decay=0.08, sustain=0.45, release=0.12, amp=1.0, advance=False)
    s.rest(0.025)
    s.note(0.26, [(0, 10), (1, 2)], "u", attack=0.005, release=0.1, amp=0.8, breath=0.3)


@_sound("listening", "Short upward 'hm?'.")
def _listening(s: _Score) -> None:
    s.note(0.22, [(0, 0), (0.55, 1), (1, 5)], "ue", attack=0.02, release=0.05, tilt=0.4)


@_sound("ack", "Tiny double blip: got it.")
def _ack(s: _Score) -> None:
    s.note(0.065, 7, "e", attack=0.004, release=0.02)
    s.rest(0.035)
    s.note(0.075, 12, "i", attack=0.004, release=0.03)


@_sound("error", "Descending two-tone 'uh-uh'.")
def _error(s: _Score) -> None:
    s.note(0.17, 4, "e", attack=0.006, release=0.03, tilt=-0.3)
    s.rest(0.05)
    s.note(0.27, [(0, -1), (1, -2.5)], "o", attack=0.006, release=0.08, tilt=-0.3)


@_sound("shutter", "Camera shutter: click and a soft noise snap.")
def _shutter(s: _Score) -> None:
    s.knock(0.05, 14, decay=0.008, overtone=1.6, amp=0.9, advance=False)
    s.noise(0.06, 2400, attack=0.002, release=0.04, amp=0.5)
    s.rest(0.03)
    s.knock(0.05, 10, decay=0.01, overtone=1.6, amp=0.8, advance=False)
    s.noise(0.07, 2000, attack=0.002, release=0.05, amp=0.45)
    s.rest(0.03)


@_sound("tick", "Short wood-block click.")
def _tick(s: _Score) -> None:
    s.knock(0.12, 7, decay=0.025)
    s.rest(0.05)


@_sound("go", "Upward arpeggio: ready, set, go!")
def _go(s: _Score) -> None:
    for semitones in (0, 4, 7):
        s.note(0.08, [(0, semitones - 0.5), (0.3, semitones)], "a", attack=0.004, release=0.025)
        s.rest(0.02)
    s.note(0.2, [(0, 12), (1, 12.5)], "o", vibrato=0.3, release=0.08)


@_sound("freeze", "Sharp two-tone 'stop!'.")
def _freeze(s: _Score) -> None:
    s.noise(0.05, 2800, attack=0.003, release=0.02, amp=0.5)
    s.note(0.12, 10, "o", attack=0.004, release=0.02, tilt=-0.2)
    s.rest(0.03)
    s.note(0.2, [(0, 5), (1, 4.5)], "o", attack=0.004, release=0.04, tilt=-0.2)


@_sound("caught", "Descending 'uh-oh'.")
def _caught(s: _Score) -> None:
    s.note(0.2, [(0, 5), (1, 6)], "a", attack=0.01, release=0.04)
    s.rest(0.07)
    s.note(0.38, [(0, 1), (0.4, 0), (1, -3)], "o", vibrato=0.3, release=0.12)


@_sound("win", "Short fanfare arpeggio: ta-da!")
def _win(s: _Score) -> None:
    for semitones in (0, 4, 7):
        s.note(0.09, semitones, "a", attack=0.004, release=0.02)
        s.rest(0.025)
    s.note(0.14, 12, "a", attack=0.004, release=0.03)
    s.rest(0.04)
    s.note(0.5, [(0, 12), (0.2, 16), (1, 16)], "ai", vibrato=0.6, release=0.18)


@_sound("snore", "Soft breathy snore in and whistly breath out.")
def _snore(s: _Score) -> None:
    s.noise(0.95, 900, center_end=1300, q=1.2, attack=0.3, release=0.3, amp=0.3, advance=False)
    s.note(0.95, [(0, -9), (1, -8)], "o", attack=0.3, release=0.3, amp=0.6, tremolo=0.85, tremolo_rate=22.0, tilt=0.3)
    s.rest(0.15)
    s.noise(0.9, 1300, center_end=800, q=1.2, attack=0.2, release=0.4, amp=0.28, advance=False)
    s.note(0.9, [(0, 5), (1, 3)], "u", attack=0.3, release=0.4, amp=0.22, tilt=0.8)


@_sound("wake", "Stretchy rising glide: good morning!")
def _wake(s: _Score) -> None:
    s.note(0.85, [(0, -5), (0.5, 2), (0.8, 8), (1, 9)], "oai", attack=0.08, vibrato=0.4, release=0.12, breath=0.06)


@_sound("arrive", "Magic arrival: a shimmering rising 'bliiim', a soft 'puff' and a happy 'I'm in!' chirp.")
def _arrive(s: _Score) -> None:
    s.noise(0.9, 1200, center_end=3200, q=2.0, attack=0.25, release=0.25, amp=0.18, advance=False)
    for offset, semitones in ((0.12, 12), (0.3, 15), (0.48, 13), (0.66, 17)):
        s.rest(offset).knock(0.09, semitones, decay=0.03, overtone=2.3, amp=0.35, advance=False).back(offset)
    s.note(0.9, [(0, 0), (0.55, 12), (1, 15)], "ii", attack=0.06, vibrato=0.5, vibrato_rate=7.0, release=0.2, amp=0.8)
    s.rest(0.05)
    s.noise(0.16, 900, attack=0.003, release=0.12, amp=0.6)
    s.rest(0.08)
    s.note(0.09, [(0, 6), (1, 7)], "i", attack=0.005, release=0.025)
    s.rest(0.03)
    s.note(0.24, [(0, 9), (0.4, 12), (1, 12.5)], "ia", vibrato=0.4, release=0.1)


SOUND_NAMES: Tuple[str, ...] = tuple(_SOUNDS)


def require_sound(name: str) -> SoundBuilder:
    if name not in _SOUNDS:
        raise ConfigError(f"Unknown sound: {name}. Available: {', '.join(SOUND_NAMES)}")
    return _SOUNDS[name][1]


def sound_description(name: str) -> str:
    require_sound(name)
    return _SOUNDS[name][0]


def render_sound(name: str, seed: str) -> bytes:
    """WAV bytes (16-bit PCM, mono, 16 kHz) of one named sound in the voice given by seed."""
    builder = require_sound(name)
    score = _Score(voice_from_seed(seed), _rng(seed, "sound", name))
    builder(score)
    return _finish(score.render())


# ---------------------------------------------------------------------------
# Creature babble ("Animalese"): text becomes voiced syllable blips, no words.

VOWEL_PITCH = {"i": 4.0, "e": 2.0, "a": 0.0, "o": -1.5, "u": -3.0}
PLOSIVES = frozenset("pbtdkgqc")
SIBILANTS = frozenset("szx")
SOFT_FRICATIVES = frozenset("fvhj")
SONORANTS = frozenset("mnlrw")
BABBLE_BASE_SEMITONES = 2.0
SYLLABLE_GAP = 0.012
WORD_GAP = 0.05
COMMA_GAP = 0.16
SENTENCE_GAP = 0.26
MIN_SYLLABLE_SECONDS = 0.06
MAX_SYLLABLE_SECONDS = 0.13
FINAL_STRETCH = {"statement": 1.3, "question": 1.35, "exclaim": 1.15}
BABBLE_TOKEN_RE = re.compile(r"[^\W_]+|[¿¡]|[.!?…]+|[,;:]|\s+")
SYLLABLE_RE = re.compile(r"([^aeiouy]*)([aeiouy]+)")


@dataclass(frozen=True)
class _Syllable:
    onset: str
    vowels: str
    gap: float
    kind: str = "statement"
    final: bool = False
    position: float = 0.0
    pitch_jitter: float = 0.0
    length_jitter: float = 0.0


def _normalize_text(text: str) -> str:
    """Lowercase and strip accents (á -> a, ñ -> n, ü -> u), dropping apostrophes inside words."""
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("'", "").replace("’", ""))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _word_syllables(word: str) -> List[Tuple[str, str]]:
    matches = SYLLABLE_RE.findall(word)
    if not matches:
        # Vowel-less words ("hmm", "brr", digits) become a closed-mouth hum.
        return [("m", "u")]
    return [(onset, nucleus.replace("y", "i")[:3]) for onset, nucleus in matches]


def _phrase_kind(marks: str) -> str:
    if "?" in marks or "¿" in marks:
        return "question"
    if "!" in marks or "¡" in marks:
        return "exclaim"
    return "statement"


def _babble_syllables(text: str) -> List[_Syllable]:
    """Split text into syllables grouped in phrases; the final punctuation sets each phrase's intonation."""
    result: List[_Syllable] = []
    phrase: List[_Syllable] = []
    marks = ""
    pending_gap = 0.0

    def close_phrase(terminal: str) -> None:
        kind = _phrase_kind(marks + terminal)
        last = len(phrase) - 1
        for index, syllable in enumerate(phrase):
            result.append(replace(syllable, kind=kind, final=index == last, position=index / max(1, last)))
        phrase.clear()

    for token in BABBLE_TOKEN_RE.findall(_normalize_text(text)):
        if token in ("¿", "¡"):
            marks += token
        elif token[0] in ".!?…":
            if phrase:
                close_phrase(token)
            marks = ""
            pending_gap = max(pending_gap, SENTENCE_GAP)
        elif token[0] in ",;:":
            pending_gap = max(pending_gap, COMMA_GAP)
        elif token.isspace():
            pending_gap = max(pending_gap, WORD_GAP)
        else:
            for index, (onset, vowels) in enumerate(_word_syllables(token)):
                gap = max(pending_gap, SYLLABLE_GAP) if index == 0 else SYLLABLE_GAP
                phrase.append(_Syllable(onset=onset, vowels=vowels, gap=gap if result or phrase else 0.0))
                pending_gap = 0.0
    if phrase:
        close_phrase("")
    return result


def _syllable_shape(syllable: _Syllable, voice: Voice) -> Tuple[float, List[Tuple[float, float]], float]:
    """Duration (seconds), pitch contour (semitones) and amplitude of one babble syllable."""
    first, last = VOWEL_PITCH[syllable.vowels[0]], VOWEL_PITCH[syllable.vowels[-1]]
    semitones = BABBLE_BASE_SEMITONES + first + syllable.pitch_jitter
    if syllable.kind == "exclaim":
        semitones += 3.0
    if syllable.kind != "question":
        semitones -= 1.5 * syllable.position
    if syllable.final and syllable.kind == "question":
        contour = [(0.0, semitones), (0.35, semitones + 0.5), (1.0, semitones + 6.0)]
    elif syllable.final and syllable.kind == "exclaim":
        contour = [(0.0, semitones), (0.3, semitones + 1.5), (1.0, semitones - 2.5)]
    elif syllable.final:
        contour = [(0.0, semitones + 0.5), (1.0, semitones - 4.0)]
    else:
        contour = [(0.0, semitones - 0.6), (0.35, semitones + 0.3), (1.0, semitones + 0.5 * (last - first) - 0.2)]
    if syllable.onset[-1:] in SONORANTS:
        contour[0] = (0.0, contour[0][1] - 1.5)
    seconds = 0.072 + 0.016 * (len(syllable.vowels) - 1) + 0.006 * min(len(syllable.onset), 2) + syllable.length_jitter
    if syllable.kind == "exclaim":
        seconds *= 0.92
    if syllable.final:
        seconds *= FINAL_STRETCH[syllable.kind]
    seconds = min(MAX_SYLLABLE_SECONDS, max(MIN_SYLLABLE_SECONDS, seconds * voice.tempo))
    return seconds, contour, 1.0 if syllable.kind == "exclaim" else 0.8


def _onset_parts(onset: str) -> List[Tuple[float, float, float, float]]:
    """Consonant onsets as tiny noise bursts: (seconds, center Hz, q, amp)."""
    parts: List[Tuple[float, float, float, float]] = []
    for consonant in [c for c in onset if c.isalpha()][-2:]:
        if consonant in PLOSIVES:
            parts.append((0.006, 2400.0, 0.9, 0.3))
        elif consonant in SIBILANTS:
            parts.append((0.022, 3000.0, 1.4, 0.25))
        elif consonant in SOFT_FRICATIVES:
            parts.append((0.02, 1800.0, 1.0, 0.2))
    return parts


def _syllable_length(syllable: _Syllable, voice: Voice) -> float:
    return syllable.gap + sum(part[0] for part in _onset_parts(syllable.onset)) + _syllable_shape(syllable, voice)[0]


def render_babble(text: str, seed: str) -> bytes:
    """WAV bytes of creature talk for text in the voice given by seed (at most MAX_BABBLE_SECONDS)."""
    if not text or not text.strip():
        raise ConfigError("Babble text must be non-empty")
    syllables = _babble_syllables(text)
    if not syllables:
        raise ConfigError("Babble text needs at least one letter or digit to turn into sounds")
    voice = voice_from_seed(seed)
    # Jitter depends only on the words, so "hi?" and "hi." share one melody and differ in intonation.
    words = " ".join(token for token in BABBLE_TOKEN_RE.findall(_normalize_text(text)) if token[0].isalnum())
    rng = _rng(seed, "babble", words)
    syllables = [
        replace(item, pitch_jitter=rng.uniform(-1.0, 1.0), length_jitter=rng.uniform(-0.006, 0.006)) for item in syllables
    ]

    budget = MAX_BABBLE_SECONDS - TAIL_SECONDS - 0.01
    kept: List[_Syllable] = []
    elapsed = 0.0
    for syllable in syllables:
        length = _syllable_length(syllable, voice)
        if elapsed + length > budget:
            break
        kept.append(syllable)
        elapsed += length
    if len(kept) < len(syllables) and not kept[-1].final:
        # Truncated mid-phrase: end on a falling syllable that fits the same slot.
        candidate = replace(kept[-1], kind="statement", final=True)
        if elapsed - _syllable_length(kept[-1], voice) + _syllable_length(candidate, voice) <= budget:
            kept[-1] = candidate

    score = _Score(voice, rng, tempo=1.0)
    for syllable in kept:
        score.rest(syllable.gap)
        parts = _onset_parts(syllable.onset)
        for seconds, center, q, amp in parts:
            score.noise(seconds, center, q=q, attack=0.001, release=min(0.01, seconds / 2), amp=amp)
        if parts:
            score.back(0.003)
        seconds, contour, amp = _syllable_shape(syllable, voice)
        soft = syllable.onset[-1:] in SONORANTS or not syllable.onset
        score.note(
            seconds,
            contour,
            syllable.vowels,
            attack=0.018 if soft else 0.007,
            release=0.03,
            amp=amp,
            tilt=-0.2 if syllable.kind == "exclaim" else 0.1,
        )
    return _finish(score.render())


# ---------------------------------------------------------------------------
# Cache and playback


def sound_dir(config: Config) -> Path:
    digest = hashlib.sha1(voice_seed(config).encode("utf-8")).hexdigest()[:12]
    return paths.home() / SOUNDS_DIR / digest


def sound_path(config: Config, name: str, force: bool = False) -> Path:
    """Cached WAV of a named sound in this pet's voice, rendered on first use."""
    require_sound(name)
    path = sound_dir(config) / f"{name}.wav"
    if force or not path.is_file():
        write_atomic(path, render_sound(name, voice_seed(config)))
    return path


def _prune_babble_cache(directory: Path) -> None:
    files = sorted(directory.glob("babble-*.wav"), key=lambda item: item.stat().st_mtime, reverse=True)
    for stale in files[BABBLE_CACHE_LIMIT:]:
        stale.unlink(missing_ok=True)


def babble_path(config: Config, text: str) -> Path:
    """Cached WAV of creature babble for text in this pet's voice."""
    if not text or not text.strip():
        raise ConfigError("Babble text must be non-empty")
    line = text.strip()
    directory = sound_dir(config)
    path = directory / f"babble-{hashlib.sha1(line.encode('utf-8')).hexdigest()[:16]}.wav"
    if not path.is_file():
        write_atomic(path, render_babble(line, voice_seed(config)))
        _prune_babble_cache(directory)
    return path


def wav_duration_seconds(path: Union[str, Path]) -> float:
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    except (wave.Error, EOFError) as exc:
        raise RuntimeError(f"Not a readable WAV file: {path} ({exc})") from exc


def play_sound(config: Config, name: str, stream_name: Optional[str] = None) -> Dict[str, Any]:
    """Play a named sound through the camera speaker; go2rtc returns when playback starts."""
    path = sound_path(config, name)
    return {
        "sound": name,
        "audio": str(path),
        "duration": round(wav_duration_seconds(path), 3),
        "go2rtc": send_audio_go2rtc(config, str(path), stream_name),
    }


def babble_play(config: Config, text: str, no_send: bool, stream_name: Optional[str] = None) -> Dict[str, Any]:
    path = babble_path(config, text)
    result: Dict[str, Any] = {"text": text, "audio": str(path), "duration": round(wav_duration_seconds(path), 3)}
    if not no_send:
        result["go2rtc"] = send_audio_go2rtc(config, str(path), stream_name)
    return result


def sound_list(config: Config) -> List[Dict[str, Any]]:
    return [
        {"name": name, "description": description, "duration": round(wav_duration_seconds(sound_path(config, name)), 3)}
        for name, (description, _) in _SOUNDS.items()
    ]


def build_sounds(config: Config, force: bool = False) -> Dict[str, Any]:
    """Pre-render every sound in this pet's voice."""
    return {
        "voice": voice_seed(config),
        "directory": str(sound_dir(config)),
        "sounds": [str(sound_path(config, name, force=force)) for name in SOUND_NAMES],
    }
