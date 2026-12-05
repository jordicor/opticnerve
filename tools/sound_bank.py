"""Build a measured, reproducible procedural bank and an offline listening page; never play audio."""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import sys
import time
import wave
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

from opticnerve import sound_grammar as grammar
from opticnerve import sounds
from opticnerve.files import write_atomic

VALENCE = {
    "greet": 0.7,
    "content": 0.5,
    "joy": 0.8,
    "question": 0.2,
    "doubt": 0.0,
    "surprise": 0.1,
    "sad": -0.6,
    "complain": -0.5,
    "bored": -0.2,
    "contact": 0.3,
    "alert": 0.0,
    "song": 0.4,
}
MIXTURES = (("joy", "doubt"), ("question", "joy"), ("surprise", "joy"), ("sad", "content"), ("bored", "question"))
REFERENCES = ("hello", "happy", "excited", "curious", "confused", "surprised", "sad", "hmph", "grumble", "freeze")


@dataclass(frozen=True)
class Utterance:
    family: str
    affect: Optional[grammar.Affect]
    variant: int
    peak_dbfs: float = -9.0
    tail: Optional[str] = None
    motif: Optional[str] = None
    reference: Optional[str] = None
    level_comparison: bool = False

    @property
    def group(self) -> str:
        if self.level_comparison:
            return "Volume comparison"
        if self.reference:
            return "Current sounds"
        if self.motif:
            return "Demo signatures"
        return f"{self.family} + {self.tail}" if self.tail else self.family


def catalog(variants: int) -> Iterator[Utterance]:
    if not 1 <= variants <= 100:
        raise ValueError("Variants must be in 1..100")
    for family, valence in VALENCE.items():
        for arousal in (0.15, 0.5, 0.85):
            for intensity in (1, 2, 3):
                for variant in range(variants):
                    yield Utterance(
                        family,
                        grammar.Affect(valence, arousal, intensity),
                        variant,
                        peak_dbfs=-15.0 if family == "song" else -9.0,
                    )
    for first, second in MIXTURES:
        for intensity in (1, 2, 3):
            affect = grammar.Affect((VALENCE[first] + VALENCE[second]) / 2, 0.5, intensity)
            for variant in range(variants):
                yield Utterance(first, affect, variant, tail=second)
    for name in REFERENCES:
        yield Utterance("reference", None, 0, reference=name)
    for person in ("demo-a", "demo-b", "demo-c"):
        for variant in range(3):
            yield Utterance("greet", grammar.Affect(0.75, 0.6), variant, motif=person)
    for level in (-3.0, -9.0, -15.0):
        yield Utterance("contact", grammar.Affect(0.3, 0.5), 0, peak_dbfs=level, level_comparison=True)


def render(item: Utterance, seed: str) -> bytes:
    if item.reference:
        return grammar.at_level(sounds.render_sound(item.reference, seed), item.peak_dbfs)
    if item.affect is None:
        raise ValueError("A generated utterance needs an affect")
    # Levels use the same waveform. The seed also makes batches and catalog order independent.
    rng = grammar.variant_rng(seed, item.family, item.affect, item.variant, item.tail, item.motif)
    if item.motif:
        style = grammar.style_for(item.affect)
        ending = grammar.greet(style, rng, item.affect)[-1]
        ending.gap = 0.06
        syllables = grammar.signature(item.motif, style, item.affect) + [ending]
    elif item.tail:
        syllables = grammar.blend(item.family, item.tail, item.affect, rng)
    else:
        syllables = grammar.FAMILIES[item.family](grammar.style_for(item.affect), rng, item.affect)
    return grammar.render(syllables, sounds.voice_from_seed(seed), rng, item.peak_dbfs)


def measurements(wav: bytes) -> dict:
    with wave.open(io.BytesIO(wav), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("Sound bank clips must be mono PCM16 WAV at 16000 Hz")
        frames = source.getnframes()
        pcm = array("h", source.readframes(frames))
    if sys.byteorder == "big":
        pcm.byteswap()
    if len(pcm) != frames or not frames:
        raise ValueError("The rendered WAV is empty or truncated")
    peak = max(abs(sample) for sample in pcm)
    if not 0 < peak < 32767:
        raise ValueError("The rendered WAV is silent or clipped")
    rms = math.sqrt(sum(sample * sample for sample in pcm) / frames)
    return {
        "seconds": frames / 16000,
        "peak_dbfs": 20 * math.log10(peak / 32767),
        "rms_dbfs": 20 * math.log10(rms / 32767),
        "sha256": hashlib.sha256(wav).hexdigest(),
        "bytes": len(wav),
    }


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Mochi listening bank</title>
<style>
:root{color-scheme:light dark;font:16px/1.5 system-ui;background:#17161a;color:#eee9e2}
body{max-width:1080px;margin:0 auto;padding:28px 20px 70px}h1{margin:0;color:#ef9ebb}h2{font-size:20px}
p{color:#c3bdc7}label{display:inline-flex;flex-direction:column;gap:4px;margin:0 16px 14px 0}
select,button{font:inherit;padding:8px 12px;border:1px solid #655966;border-radius:8px;background:#29232d;color:#fff}
button{cursor:pointer}#rows{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
article{border:1px solid #55434f;border-radius:12px;background:#231f27;padding:16px}article p{font-size:14px}
audio{width:100%}small{color:#bdb4c2}a{color:#ef9ebb}#pager{margin-top:22px;display:flex;align-items:center;gap:20px}
</style><body><h1>Mochi listening bank</h1><p>__SUMMARY__</p>
<p>Choose a family and compare variants. Nothing plays until you press Play. Current sounds are included at the
same -9 dBFS peak as the new calls; songs are softer. Demo signatures use invented IDs. The camera speaker will
sound different: listening here does not validate its volume or quality.</p>
<label>Family<select id="family"></select></label>
<label>Intensity<select id="intensity"><option value="">All</option><option>1</option><option>2</option><option>3</option></select></label>
<label>Arousal<select id="arousal"><option value="">All</option><option>0.15</option><option>0.5</option><option>0.85</option></select></label>
<p><a href="manifest.json">Measurements and reproducibility manifest</a></p>
<div id="rows"></div><div id="pager"><button id="previous">Previous</button><span id="count"></span><button id="next">Next</button></div>
<script>
const clips=__CLIPS__, size=12;
let offset=0;
const family=document.querySelector('#family'), intensity=document.querySelector('#intensity'), arousal=document.querySelector('#arousal');
for(const group of [...new Set(clips.map(c=>c.group))]){const option=document.createElement('option');option.textContent=group;family.append(option);}
function show(){
 const selected=clips.filter(c=>c.group===family.value&&(!intensity.value||c.affect?.intensity===Number(intensity.value))&&(!arousal.value||c.affect?.arousal===Number(arousal.value)));
 const rows=document.querySelector('#rows');rows.querySelectorAll('audio').forEach(audio=>audio.pause());rows.replaceChildren();
 for(const clip of selected.slice(offset,offset+size)){
  const card=document.createElement('article'), title=document.createElement('h2'), note=document.createElement('p'), audio=document.createElement('audio'), metric=document.createElement('small');
  title.textContent=(clip.reference||clip.motif||clip.group)+' · variant '+(clip.variant+1);
  note.textContent=clip.affect?`Intensity ${clip.affect.intensity} · arousal ${clip.affect.arousal} · valence ${clip.affect.valence}`:'Current fixed sound, normalized for comparison';
  audio.controls=true;audio.preload='none';audio.src=clip.file;
  audio.addEventListener('play',()=>document.querySelectorAll('audio').forEach(other=>{if(other!==audio)other.pause();}));
  metric.textContent=`${clip.seconds.toFixed(2)} s · peak ${clip.peak_dbfs.toFixed(1)} dBFS · RMS ${clip.rms_dbfs.toFixed(1)} dBFS`;
  card.append(title,note,audio,metric);rows.append(card);
 }
 document.querySelector('#count').textContent=selected.length?`${offset+1}–${Math.min(offset+size,selected.length)} of ${selected.length}`:'No samples for these filters';
 document.querySelector('#previous').disabled=offset===0;document.querySelector('#next').disabled=offset+size>=selected.length;
}
for(const select of [family,intensity,arousal])select.addEventListener('change',()=>{
 if(select===family){intensity.value=arousal.value='';intensity.disabled=arousal.disabled=family.value==='Current sounds';}
 offset=0;show();
});
document.querySelector('#previous').onclick=()=>{offset=Math.max(0,offset-size);show();};
document.querySelector('#next').onclick=()=>{offset+=size;show();};
show();
</script></body></html>"""


def listening_page(seed: str, clips: list[dict], summary: dict) -> str:
    description = (
        f"Voice: {seed}. {len(clips):,} clips, {summary['audio_seconds']:.1f} seconds of audio. "
        "Procedural drafts for listening; runtime sound selection has not changed."
    )
    return PAGE.replace("__SUMMARY__", html.escape(description)).replace("__CLIPS__", json.dumps(clips).replace("<", "\\u003c"))


def build_bank(output: Path, seed: str, variants: int = 20, batch_size: int = 100, pause_seconds: float = 1.0) -> dict:
    if not seed.strip():
        raise ValueError("A voice seed is required")
    if batch_size < 1 or not math.isfinite(pause_seconds) or not 0 <= pause_seconds <= 60:
        raise ValueError("Batch size must be positive and pause seconds must be in 0..60")
    items = list(catalog(variants))
    output.mkdir(parents=True, exist_ok=False)
    (output / "clips").mkdir()
    started = time.perf_counter()
    clips = []
    for index, item in enumerate(items):
        render_started = time.perf_counter()
        wav = render(item, seed)
        render_seconds = time.perf_counter() - render_started
        metrics = measurements(wav)
        if abs(metrics["peak_dbfs"] - item.peak_dbfs) > 0.01:
            raise ValueError(f"Clip {index} did not reach its requested peak level")
        name = f"clips/{index:05d}.wav"
        write_atomic(output / name, wav)
        recipe = asdict(item)
        recipe["target_peak_dbfs"] = recipe.pop("peak_dbfs")
        clips.append({**recipe, "group": item.group, "file": name, **metrics, "render_seconds": render_seconds})
        if (index + 1) % batch_size == 0:
            print(json.dumps({"rendered": index + 1, "total": len(items)}), flush=True)
            if index + 1 < len(items):
                time.sleep(pause_seconds)
    summary = {
        "clips": len(clips),
        "audio_seconds": sum(c["seconds"] for c in clips),
        "render_seconds": sum(c["render_seconds"] for c in clips),
        "elapsed_seconds": time.perf_counter() - started,
        "wav_bytes": sum(c["bytes"] for c in clips),
        "duplicate_wavs": len(clips) - len({c["sha256"] for c in clips}),
        "min_seconds": min(c["seconds"] for c in clips),
        "max_seconds": max(c["seconds"] for c in clips),
    }
    sources = {
        Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in (__file__, grammar.__file__, sounds.__file__)
    }
    manifest = {
        "status": "complete",
        "seed": seed,
        "variants": variants,
        "batch_size": batch_size,
        "pause_seconds": pause_seconds,
        "source_sha256": sources,
        "summary": summary,
        "clips": clips,
    }
    write_atomic(output / "index.html", listening_page(seed, clips, summary).encode("utf-8"))
    write_atomic(output / "manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory (existing directories are refused)")
    parser.add_argument("--seed", default="kawaii:mochi", help="persona:pet-name voice seed")
    parser.add_argument("--variants", type=int, default=20, help="variants per affect (1..100)")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--pause-seconds", type=float, default=1.0)
    args = parser.parse_args()
    summary = build_bank(args.output, args.seed, args.variants, args.batch_size, args.pause_seconds)
    print(json.dumps({**summary, "page": str((args.output / "index.html").resolve())}), flush=True)


if __name__ == "__main__":
    main()
