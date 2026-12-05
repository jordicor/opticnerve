# Procedural listening bank

From the repository root, use the Python environment where the bridge is installed:

```console
python -m tools.sound_bank ../sound-bank --seed kawaii:mochi
```

The output directory must be new. The default build renders 2,482 WAV clips on one
thread, pausing for one second after each batch of 100. Use `--variants 2` for a
smaller audition. `--batch-size` and `--pause-seconds` control the batches.

Open `index.html` alongside its `clips/` directory. The page works locally without
a server or a network connection and plays audio only when requested. Filters and
pagination keep the full bank manageable; playback stops the previous clip.

The bank contains 12 intent families at three arousal levels and three intensities,
five mixtures at three intensities, ten current sounds for comparison, three
invented signature motifs with three greetings each, and one call at three levels.
Signatures are demonstrations: no enrolled person's data is read. The medium-level
volume example intentionally repeats the matching contact sample.

`manifest.json` records each clip's intent, affect, variant, duration, measured peak
and RMS, SHA-256, and render time, plus the source hashes and aggregate statistics.
The seed and utterance parameters determine the WAV independently of the batch
order. Calls and references peak at -9 dBFS; songs peak at -15 dBFS. Synthesis reuses
the bridge's mono PCM16/16 kHz output and speaker-band filters. Clipped or silent
output fails the build. A failed build leaves its partial output for inspection,
without a completed listening page; use a new directory for the next attempt.

This is an offline listening tool. Runtime sound selection, recent-variant
avoidance, person-specific greetings, and ElevenLabs timbre integration are not
enabled by generating a bank. Choose the preferred families and listen through the
camera speaker before integrating them into the pet's behavior.
