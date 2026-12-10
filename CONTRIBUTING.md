# Contributing

Thanks for wanting to help! New gestures, sounds, personas, behaviors, games,
translations and camera compatibility reports are all very welcome.

## Development setup

```bash
git clone <repo-url> && cd opticnerve
uv sync --all-extras --group dev
uv run python -m unittest discover -s . -p "test_*.py" -t .
uv run ruff check opticnerve tests
```

Run focused tests for the behavior you change; the commands above are the full engine checks.
Format only changed files. Broaden testing for shared behavior or unresolved failures, and report
what was actually checked. Documentation-only edits do not require the full suite.

You do not need a camera for most work:

- Record a clip once (`opticnerve record --seconds 30`) or use any video, then
  replay it with `--video-source loop-file:clip.mp4`.
- `--dry-run` runs behaviors, games and agents with a recording body that logs
  every action instead of moving or speaking.
- Offline tests may use localhost sockets, but never real hardware, external providers or the OS keyring.

## Style

- Code, identifiers, strings and comments in US English.
- **Fail fast.** Raise `ConfigError` with an actionable message for user or
  configuration mistakes and `RuntimeError` for runtime failures. No silent
  fallbacks or compatibility shims. A new recovery or retry path needs a concrete reason and the owner's approval.
- Optional dependencies are imported lazily with an install hint.
- Timers, rules, scores and randomness live in code (seedable), never inside an LLM.
- Mask anything that may contain credentials (`security.mask_secret`).

## Adding content

- **Gestures:** `opticnerve/data/gestures.json`. Expressive gestures must
  return home (sum of velocity × seconds is zero); the tests check it.
- **Personas:** a folder in `opticnerve/data/personas/` with `persona.json`,
  `prompt.<lang>.md` and `phrases.<lang>.json` for every language. Phrase keys must
  match the other personas.
- **Sounds:** procedural recipes in `opticnerve/sounds.py`; keep energy between
  300 and 3400 Hz (the camera speaker is telephone-band).
- **Translations:** add `prompt.<lang>.md` and `phrases.<lang>.json` to every persona
  and the language code to `config.LANGUAGES`.

## Camera compatibility reports

Please open an issue with the camera model, hardware and firmware versions, and the
output of `opticnerve doctor --live --json` with personal data removed. Tell us
what worked: video, PTZ, gestures, speaker, privacy mode, LED, spotlight.

## Privacy

Never include real IP addresses, usernames, passwords, recordings of other people or
anything from your bridge home in issues, pull requests or test fixtures.
