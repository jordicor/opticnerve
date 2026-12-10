import hashlib
import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from opticnerve import sound_grammar as grammar
from opticnerve import sounds
from opticnerve.files import write_atomic
from tools.sound_bank import Utterance, build_bank, catalog, measurements, render


class SoundBankTests(unittest.TestCase):
    def test_variants_are_reproducible_and_distinct_in_every_family(self):
        affect = grammar.Affect(0.3, 0.5)
        style = grammar.style_for(affect)
        for family, builder in grammar.FAMILIES.items():
            with self.subTest(family=family):
                first = builder(style, grammar.variant_rng("test:pet", family, affect, 0), affect)
                again = builder(style, grammar.variant_rng("test:pet", family, affect, 0), affect)
                other = builder(style, grammar.variant_rng("test:pet", family, affect, 1), affect)
                self.assertEqual(first, again)
                self.assertNotEqual(first, other)
        for family in ("greet", "joy", "sad", "song"):
            with self.subTest(rendered_family=family):
                item = Utterance(family, affect, 0)
                wav = render(item, "test:pet")
                self.assertEqual(wav, render(item, "test:pet"))
                self.assertNotEqual(wav, render(replace(item, variant=1), "test:pet"))
                self.assertAlmostEqual(measurements(wav)["peak_dbfs"], -9, delta=0.01)

    def test_mixed_emotions_and_demo_signatures_have_distinct_audio(self):
        base = Utterance("joy", grammar.Affect(0.4, 0.6), 0)
        wavs = [
            render(item, "test:pet")
            for item in (
                base,
                replace(base, tail="doubt"),
                replace(base, motif="demo-a"),
                replace(base, motif="demo-b"),
            )
        ]
        self.assertEqual(len({hashlib.sha256(wav).digest() for wav in wavs}), 4)

    def test_volume_comparison_changes_level_but_not_duration(self):
        item = Utterance("contact", grammar.Affect(0.3, 0.5), 0)
        levels = [measurements(render(replace(item, peak_dbfs=level), "test:pet")) for level in (-3, -9, -15)]
        self.assertEqual(len({result["seconds"] for result in levels}), 1)
        for result, level in zip(levels, (-3, -9, -15)):
            self.assertAlmostEqual(result["peak_dbfs"], level, delta=0.01)
        self.assertAlmostEqual(levels[0]["rms_dbfs"] - levels[2]["rms_dbfs"], 12, delta=0.01)

    def test_intensity_lengthens_the_calm_and_contact_families_with_the_same_variation(self):
        for family in ("content", "bored", "contact", "song"):
            durations = []
            for intensity in (1, 2, 3):
                affect = grammar.Affect(0.3, 0.5, intensity)
                rng = random.Random(1)
                syllables = grammar.FAMILIES[family](grammar.style_for(affect), rng, affect)
                wav = grammar.render(syllables, sounds.voice_from_seed("test:pet"), rng, -9)
                durations.append(measurements(wav)["seconds"])
            with self.subTest(family=family):
                self.assertLess(durations[0], durations[1])
                self.assertLess(durations[1], durations[2])

    def test_mixtures_preserve_the_defining_question_and_sadness_contours(self):
        question = grammar.blend("question", "joy", grammar.Affect(0.3, 0.5), random.Random(1))
        sadness = grammar.blend("sad", "content", grammar.Affect(-0.3, 0.5), random.Random(3))
        self.assertGreater(max(s.contour[-1][1] - s.contour[0][1] for s in question), 3.5)
        self.assertLess(min(s.contour[-1][1] - s.contour[0][1] for s in sadness), -5)

    def test_invalid_affect_and_levels_fail(self):
        for args in ((2, 0.5, 2), (0, float("nan"), 2), (0, 0.5, True), (0, 0.5, 4)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                grammar.Affect(*args)
        item = Utterance("contact", grammar.Affect(0.3, 0.5), 0, peak_dbfs=1.0)
        with self.assertRaises(ValueError):
            render(item, "test:pet")

    def test_a_small_bank_is_complete_measured_and_does_not_overwrite(self):
        items = [Utterance("contact", grammar.Affect(0.3, 0.5), index, peak_dbfs=level) for index, level in enumerate((-9, -15))]
        with tempfile.TemporaryDirectory() as root, patch("tools.sound_bank.catalog", return_value=iter(items)):
            output = Path(root) / "bank"
            summary = build_bank(output, "test:</script>pet", batch_size=1, pause_seconds=0)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual((summary["clips"], summary["duplicate_wavs"]), (2, 0))
            for clip in manifest["clips"]:
                wav = (output / clip["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(wav).hexdigest(), clip["sha256"])
                recipe = Utterance(
                    clip["family"], grammar.Affect(**clip["affect"]), clip["variant"], peak_dbfs=clip["target_peak_dbfs"]
                )
                self.assertEqual(render(recipe, manifest["seed"]), wav)
            page = (output / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("test:</script>", page)
            self.assertNotIn("autoplay", page)
            with self.assertRaises(FileExistsError):
                build_bank(output, "another voice")

    def test_catalog_covers_all_families_intensities_mixtures_and_references(self):
        items = list(catalog(2))
        self.assertEqual({item.family for item in items if not item.reference}, set(grammar.FAMILIES))
        self.assertEqual({item.affect.intensity for item in items if item.affect}, {1, 2, 3})
        mixtures = [item for item in items if item.tail]
        self.assertTrue(mixtures)
        self.assertTrue(all(item.family in grammar.FAMILIES and item.tail in grammar.FAMILIES for item in mixtures))
        self.assertEqual({item.variant for item in mixtures}, {0, 1})
        references = [item for item in items if item.reference]
        self.assertTrue(references)
        self.assertTrue(all(item.affect is None and item.reference in sounds.SOUND_NAMES for item in references))
        for invalid in (0, 101):
            with self.subTest(variants=invalid), self.assertRaises(ValueError):
                list(catalog(invalid))

    def test_failed_listening_page_does_not_mark_the_bank_complete(self):
        def save(path, data):
            if path.name == "index.html":
                raise OSError("Cannot save the listening page")
            return write_atomic(path, data)

        items = [Utterance("contact", grammar.Affect(0.3, 0.5), 0)]
        with (
            tempfile.TemporaryDirectory() as root,
            patch("tools.sound_bank.catalog", return_value=iter(items)),
            patch("tools.sound_bank.write_atomic", side_effect=save),
        ):
            output = Path(root) / "bank"
            with self.assertRaises(OSError):
                build_bank(output, "test:pet", pause_seconds=0)
            self.assertFalse((output / "manifest.json").exists())
