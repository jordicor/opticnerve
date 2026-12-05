"""Procedural sound grammar for offline banks and listening experiments.

Families preserve an intent's contour while affect and seeded variations change
pitch, rhythm, duration, vowels, and texture. Synthesis reuses sounds.py's voice
and speaker-band filters. Runtime sound selection is unchanged.
"""

from __future__ import annotations

import hashlib
import io
import math
import random
import sys
import wave
from array import array
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import sounds as synth

LOWEST_SEMITONE = -9.0
HIGHEST_SEMITONE = 17.0
DEFAULT_LEVEL_DBFS = synth.PEAK_DBFS


@dataclass(frozen=True)
class Affect:
    valence: float
    arousal: float
    intensity: int = 2

    def __post_init__(self) -> None:
        if not math.isfinite(self.valence) or not -1 <= self.valence <= 1:
            raise ValueError("Valence must be finite and in -1..1")
        if not math.isfinite(self.arousal) or not 0 <= self.arousal <= 1:
            raise ValueError("Arousal must be finite and in 0..1")
        if type(self.intensity) is not int or not 1 <= self.intensity <= 3:
            raise ValueError("Intensity must be an integer in 1..3")


@dataclass
class Syllable:
    seconds: float
    contour: List[Tuple[float, float]]
    vowels: str
    gap: float = 0.0
    shape: Dict[str, float] = field(default_factory=dict)
    # (seconds, center Hz, end Hz, amp, lead): lead=True plays the noise before the note, else under it.
    noise: Optional[Tuple[float, float, float, float, bool]] = None


@dataclass(frozen=True)
class Style:
    center: float
    span: float
    syllable: float
    gap: float
    vibrato: float
    vibrato_rate: float
    breath: float
    tilt: float
    vowels: Tuple[str, ...]


BRIGHT_VOWELS = ("i", "ie", "ei", "ia")
NEUTRAL_VOWELS = ("a", "e", "ae", "ea")
DARK_VOWELS = ("o", "u", "ou", "uo")
PENTATONIC = (0, 2, 4, 7, 9, 12)
SONG_CELLS = ((0, 1), (1, 2, 1), (2, 1, 0), (0, 2), (3, 2), (2, 3, 4), (4, 3, 1), (1, 0))


def style_for(affect: Affect) -> Style:
    """The audible parameters of an affect: higher and wider when excited, brighter vowels when good."""
    v, a, k = affect.valence, affect.arousal, affect.intensity
    pool = BRIGHT_VOWELS if v > 0.35 else DARK_VOWELS if v < -0.25 else NEUTRAL_VOWELS
    return Style(
        center=-3.0 + 7.0 * a + 2.0 * v,
        span=(2.0 + 6.0 * a) * (0.7 + 0.2 * k),
        syllable=(0.24 - 0.13 * a) * (0.65 + 0.175 * k),
        gap=0.05 - 0.03 * a,
        vibrato=0.12 + 0.3 * max(0.0, v) + 0.45 * max(0.0, -v),
        vibrato_rate=4.5 + 3.0 * a,
        breath=0.02 + (0.06 if v < 0 else 0.03) * (1.0 - a),
        tilt=0.45 * (1.0 - a) - 0.15 * v,
        vowels=pool,
    )


Builder = Callable[[Style, random.Random, Affect], List[Syllable]]


def greet(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """Short rising pickups, then a longer note that peaks and settles: 'he-llo!'."""
    out: List[Syllable] = []
    first = st.center + rng.uniform(-0.7, 0.7)
    pickups = 1 if af.intensity < 3 else 2
    for index in range(pickups):
        base = first + index * st.span * 0.25
        out.append(
            Syllable(
                st.syllable * rng.uniform(0.55, 0.75),
                [(0, base), (1, base + st.span * 0.3)],
                rng.choice(st.vowels),
                gap=st.gap * 0.6 if index else 0.0,
                shape={"attack": 0.008, "release": 0.03},
            )
        )
    top = first + st.span * 0.8 + rng.uniform(-0.5, 0.5)
    out.append(
        Syllable(
            st.syllable * rng.uniform(1.2, 1.6),
            [(0, top - st.span * 0.5), (0.45, top), (1, top - 1.5)],
            rng.choice(("ao", "ai", "ea", "a")),
            gap=st.gap,
            shape={"vibrato": st.vibrato + 0.1, "vibrato_rate": st.vibrato_rate, "release": 0.12},
        )
    )
    return out


def content(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """The resting state: a low, slow, gently falling hum with a purr-like flutter."""
    out: List[Syllable] = []
    for index in range(rng.choice((1, 1, 2))):
        start = st.center + rng.uniform(-0.5, 0.8) - index * 1.0
        out.append(
            Syllable(
                st.syllable * rng.uniform(2.6, 3.4) * (0.75 if index else 1.0),
                [(0, start), (0.3, start + 0.8), (1, start - 2.0 - rng.uniform(0.0, 1.0))],
                rng.choice(("u", "uo", "ou")),
                gap=0.12 if index else 0.0,
                shape={
                    "attack": 0.08,
                    "release": 0.25,
                    "vibrato": 0.2,
                    "vibrato_rate": 4.0,
                    "tremolo": 0.3,
                    "tremolo_rate": 24.0,
                    "breath": st.breath + 0.03,
                    "tilt": st.tilt + 0.3,
                },
            )
        )
    return out


def joy(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """Bouncy climbing notes; more of them, higher and longer with the intensity."""
    count = 1 + 2 * af.intensity + rng.choice((0, 0, 1))
    step = st.span / count
    base = st.center - st.span * 0.3
    out: List[Syllable] = []
    for index in range(count - 1):
        bounce = 1.2 if index % 2 and rng.random() < 0.5 else 0.0
        pitch = base + index * step + bounce + rng.uniform(-0.6, 0.6)
        out.append(
            Syllable(
                st.syllable * rng.uniform(0.38, 0.5),
                [(0, pitch - 1.0), (0.35, pitch), (1, pitch + 0.3)],
                rng.choice(st.vowels),
                gap=0.0 if index == 0 else st.gap * 0.5,
                shape={"attack": 0.005, "release": 0.025},
            )
        )
    top = base + st.span + rng.uniform(0.0, 1.0)
    ending = 0.5 if af.intensity < 3 else -1.0
    out.append(
        Syllable(
            st.syllable * rng.uniform(0.8, 1.1) * (0.8 + 0.2 * af.intensity),
            [(0, top - 1.5), (0.3, top), (1, top + ending)],
            rng.choice(("ia", "ie", "a")),
            gap=st.gap * 0.5,
            shape={"vibrato": st.vibrato + 0.2, "vibrato_rate": st.vibrato_rate + 1.0, "release": 0.1},
        )
    )
    return out


def question(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """'Hm?': an optional pickup, then a note that turns up at the end."""
    out: List[Syllable] = []
    if rng.random() < 0.5:
        pitch = st.center + rng.uniform(-0.5, 0.5)
        out.append(
            Syllable(
                st.syllable * 0.6,
                [(0, pitch), (1, pitch + 0.5)],
                rng.choice(st.vowels + ("u",)),
                shape={"attack": 0.01, "release": 0.03, "tilt": st.tilt},
            )
        )
    pitch = st.center - 1.0 + rng.uniform(-0.5, 0.5)
    out.append(
        Syllable(
            st.syllable * rng.uniform(1.4, 2.0),
            [(0, pitch), (0.45, pitch + 0.8), (0.65, pitch + 0.4), (1, pitch + st.span * 0.9 + rng.uniform(0.0, 1.5))],
            rng.choice(("ue", "ui", "ae", "e")),
            gap=st.gap,
            shape={"attack": 0.03, "vibrato": 0.12, "release": 0.06, "tilt": st.tilt},
        )
    )
    return out


def doubt(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """'Huh-uh?': a contour that rises, falls and rises again without deciding."""
    pitch = st.center + rng.uniform(-0.5, 0.5)
    width = st.span * 0.45
    return [
        Syllable(
            st.syllable * rng.uniform(0.8, 1.0),
            [(0, pitch + width * 0.6), (0.5, pitch - width * 0.3), (1, pitch + width * 0.2)],
            rng.choice(("e", "a", "ea")),
            shape={"release": 0.04},
        ),
        Syllable(
            st.syllable * rng.uniform(1.5, 1.9),
            [(0, pitch), (0.3, pitch - width * 0.5), (0.65, pitch + width), (1, pitch + width * 0.4)],
            rng.choice(("ue", "ua", "e")),
            gap=st.gap + 0.02,
            shape={"vibrato": 0.5, "vibrato_rate": 7.0, "release": 0.1},
        ),
    ]


def surprise(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """A quick gasp and a high 'oh!' that jumps and settles."""
    pitch = st.center + 2.0 + rng.uniform(-0.5, 0.5)
    rise = st.span * (0.8 + 0.2 * af.intensity)
    return [
        Syllable(
            st.syllable * rng.uniform(1.1, 1.5),
            [(0, pitch), (0.22, pitch + rise), (1, pitch + rise - 2.0)],
            rng.choice(("o", "oa", "a")),
            noise=(0.07, 2200.0, 2200.0, 0.5, True),
            shape={"attack": 0.006, "vibrato": 0.35, "release": 0.1},
        )
    ]


def sad(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """A slow falling glide with wide vibrato; deeper and longer with the intensity."""
    pitch = st.center + 2.0 + rng.uniform(-0.5, 0.5)
    drop = 3.0 + 1.5 * af.intensity + rng.uniform(0.0, 1.0)
    out: List[Syllable] = []
    if af.intensity >= 2 and rng.random() < 0.6:
        out.append(
            Syllable(
                st.syllable * 0.9,
                [(0, pitch + 1.0), (1, pitch)],
                rng.choice(st.vowels),
                shape={"attack": 0.05, "release": 0.08, "breath": st.breath, "tilt": st.tilt},
            )
        )
    out.append(
        Syllable(
            st.syllable * rng.uniform(3.2, 4.2) * (0.8 + 0.15 * af.intensity),
            [(0, pitch), (0.25, pitch - 0.4), (1, pitch - drop)],
            rng.choice(("ou", "u", "o")),
            gap=st.gap + 0.04 if out else 0.0,
            shape={
                "attack": 0.07,
                "vibrato": st.vibrato,
                "vibrato_rate": 4.8,
                "release": 0.25,
                "breath": st.breath,
                "tilt": st.tilt,
            },
        )
    )
    return out


def complain(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """A small 'hmph' puff, or a rough low grumble when it is bigger."""
    pitch = st.center - 3.0 + rng.uniform(-0.5, 0.5)
    if af.intensity == 1 or rng.random() < 0.35:
        return [
            Syllable(0.09, [(0, pitch + 4.0), (1, pitch + 3.0)], "u", shape={"attack": 0.006, "release": 0.02}),
            Syllable(
                0.17,
                [(0, pitch), (1, pitch - 3.0)],
                "u",
                gap=0.02,
                noise=(0.14, 1500.0, 900.0, 0.6, False),
                shape={"attack": 0.006, "release": 0.06, "breath": 0.3},
            ),
        ]
    return [
        Syllable(
            st.syllable * rng.uniform(2.8, 3.6),
            [(0, pitch), (0.3, pitch - 2.0), (0.6, pitch - 0.5), (1, pitch - 3.0)],
            rng.choice(("o", "ou", "uo")),
            shape={
                "attack": 0.04,
                "vibrato": 0.8,
                "vibrato_rate": 4.5,
                "tremolo": 0.4 + 0.1 * af.intensity,
                "tremolo_rate": 27.0,
                "breath": 0.08,
                "release": 0.15,
                "tilt": -0.2,
            },
        )
    ]


def bored(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """A breathy sigh that sinks."""
    pitch = st.center + 1.0 + rng.uniform(-0.5, 0.5)
    return [
        Syllable(
            st.syllable * rng.uniform(3.0, 3.8),
            [(0, pitch), (0.3, pitch + 0.5), (1, pitch - 4.0 - rng.uniform(0.0, 1.5))],
            rng.choice(("eu", "au", "ou")),
            noise=(0.4, 2000.0, 1100.0, 0.28, False),
            shape={"attack": 0.08, "release": 0.25, "breath": 0.2, "tilt": 0.5},
        )
    ]


def contact(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """The contact call ('are you there?'): two clear notes, the second one higher."""
    pitch = st.center + 1.0 + rng.uniform(-0.4, 0.4)
    length = st.syllable * rng.uniform(0.7, 0.9)
    vowel = rng.choice(("e", "ei", "i"))
    up = 2.0 + rng.choice((0.0, 1.0, 2.0))
    return [
        Syllable(length, [(0, pitch - 0.5), (0.4, pitch), (1, pitch)], vowel, shape={"attack": 0.01, "release": 0.04}),
        Syllable(
            length * 1.15,
            [(0, pitch + up - 0.5), (0.4, pitch + up), (1, pitch + up + 1.5)],
            vowel,
            gap=0.09,
            shape={"attack": 0.01, "release": 0.06, "vibrato": 0.1},
        ),
    ]


def alert(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """A clear two-tone notice, steady and plain: it says what it is, nothing cuter."""
    pitch = st.center + rng.uniform(-0.3, 0.3)
    pattern = [
        Syllable(0.14, [(0, pitch + 5.0), (1, pitch + 5.0)], "o", shape={"attack": 0.004, "release": 0.03, "tilt": -0.2}),
        Syllable(0.2, [(0, pitch), (1, pitch - 0.3)], "o", gap=0.04, shape={"attack": 0.004, "release": 0.05, "tilt": -0.2}),
    ]
    if af.intensity >= 3:
        second = [Syllable(s.seconds, s.contour, s.vowels, gap=s.gap or 0.18, shape=s.shape) for s in pattern]
        return pattern + second
    return pattern


def song(st: Style, rng: random.Random, af: Affect) -> List[Syllable]:
    """Humming to itself: short pentatonic cells recombined, soft, ending on a fall (like birdsong syllables)."""
    root = st.center - 2.0
    degrees = [degree for _ in range(rng.randint(3, 5)) for degree in rng.choice(SONG_CELLS)]
    out: List[Syllable] = []
    for index, degree in enumerate(degrees):
        last = index == len(degrees) - 1
        pitch = root + PENTATONIC[degree] + rng.uniform(-0.2, 0.2)
        length = st.syllable * rng.choice((0.8, 1.0, 1.0, 1.6)) * (1.8 if last else 1.0)
        gap = 0.0 if index == 0 else st.gap * 2.0 if rng.random() < 0.2 else 0.015
        out.append(
            Syllable(
                length,
                [(0, pitch - 0.4), (0.25, pitch), (1, pitch - (2.0 if last else 0.1))],
                rng.choice(("u", "o", "a", "ua")),
                gap=gap,
                shape={
                    "attack": 0.03,
                    "release": 0.2 if last else 0.05,
                    "vibrato": 0.2 if last else 0.05,
                    "tilt": st.tilt + 0.3,
                    "amp": 0.9,
                },
            )
        )
    return out


FAMILIES: Dict[str, Builder] = {
    "greet": greet,
    "content": content,
    "joy": joy,
    "question": question,
    "doubt": doubt,
    "surprise": surprise,
    "sad": sad,
    "complain": complain,
    "bored": bored,
    "contact": contact,
    "alert": alert,
    "song": song,
}


def signature_motif(person: str) -> Tuple[Tuple[int, ...], Tuple[float, ...], str]:
    """Three pentatonic degrees, a rhythm and a vowel derived from a person's id: always the same for them."""
    rng = random.Random(int.from_bytes(hashlib.sha256(f"signature|{person}".encode("utf-8")).digest()[:8], "big"))
    degrees = tuple(rng.choice(PENTATONIC[:5]) for _ in range(3))
    rhythm = rng.choice(((1.0, 1.0, 2.0), (1.0, 2.0, 1.0), (2.0, 1.0, 1.0), (1.0, 1.0, 1.5)))
    vowel = rng.choice(("i", "e", "ie", "ei"))
    return degrees, rhythm, vowel


def signature(person: str, st: Style, af: Affect) -> List[Syllable]:
    degrees, rhythm, vowel = signature_motif(person)
    root = st.center + 1.0
    beat = 0.09 * (1.25 - 0.25 * af.arousal)
    return [
        Syllable(
            beat * length,
            [(0, root + degree - 0.6), (0.3, root + degree), (1, root + degree)],
            vowel,
            gap=0.0 if index == 0 else 0.03,
            shape={"attack": 0.006, "release": 0.04, "vibrato": 0.15 if index == 2 else 0.0},
        )
        for index, (degree, length) in enumerate(zip(degrees, rhythm))
    ]


def mix(first: Affect, second: Affect) -> Affect:
    return Affect(
        (first.valence + second.valence) / 2.0,
        (first.arousal + second.arousal) / 2.0,
        max(first.intensity, second.intensity),
    )


def blend(body_family: str, tail_family: str, affect: Affect, rng: random.Random) -> List[Syllable]:
    """Two emotions at once: the body of one family, the ending of the other, in the averaged affect."""
    st = style_for(affect)
    body = FAMILIES[body_family](st, rng, affect)
    tail = FAMILIES[tail_family](st, rng, affect)
    # Question and sadness carry their defining rise/fall in the last syllable, after an optional pickup.
    kept = body if len(body) == 1 or body_family in {"question", "sad"} else body[:-1]
    ending = tail[-1]
    ending.gap = max(ending.gap, st.gap)
    return kept + [ending]


def render(syllables: Sequence[Syllable], voice: synth.Voice, rng: random.Random, level_dbfs: float) -> bytes:
    if not math.isfinite(level_dbfs) or not -60 <= level_dbfs <= synth.PEAK_DBFS:
        raise ValueError(f"Peak level must be finite and in -60..{synth.PEAK_DBFS} dBFS")
    score = synth._Score(voice, rng)
    for syllable in syllables:
        score.rest(syllable.gap)
        contour = [(t, max(LOWEST_SEMITONE, min(HIGHEST_SEMITONE, value))) for t, value in syllable.contour]
        if syllable.noise is not None:
            seconds, center, end, amp, lead = syllable.noise
            score.noise(seconds, center, center_end=end, attack=0.01, release=0.04 if lead else 0.2, amp=amp, advance=lead)
        score.note(syllable.seconds, contour, syllable.vowels, **syllable.shape)
    return at_level(synth._finish(score.render()), level_dbfs)


def at_level(wav_bytes: bytes, level_dbfs: float) -> bytes:
    """Scale a clip normalized to PEAK_DBFS down to another peak level."""
    if not math.isfinite(level_dbfs) or not -60 <= level_dbfs <= synth.PEAK_DBFS:
        raise ValueError(f"Peak level must be finite and in -60..{synth.PEAK_DBFS} dBFS")
    gain = 10.0 ** ((level_dbfs - synth.PEAK_DBFS) / 20.0)
    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        params = source.getparams()
        pcm = array("h", source.readframes(source.getnframes()))
    if sys.byteorder == "big":
        pcm.byteswap()
    scaled = array("h", (int(round(sample * gain)) for sample in pcm))
    if sys.byteorder == "big":
        scaled.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setparams(params)
        target.writeframes(scaled.tobytes())
    return out.getvalue()


def duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        return source.getnframes() / float(source.getframerate())


def variant_rng(seed: str, *parts: object) -> random.Random:
    digest = hashlib.sha256("|".join([seed, *map(str, parts)]).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))
