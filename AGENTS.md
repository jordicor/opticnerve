# AGENTS.md

Instructions for agents working on **Opticnerve**, the shared engine for AI camera control,
voice, perception and memory. It supports home cameras and a phone/Pocket recording companion.
Read [README.md](README.md) for the overview and [CONTRIBUTING.md](CONTRIBUTING.md) for development setup.

## Golden rules

- **Respect the authorized scope.** Do not commit, push, publish or deploy without authorization.
  Reuse authorization already given for this task; do not ask again for routine steps it covers.
- **Keep secrets out of chat and Git.** Never ask for passwords, API keys or PINs in chat, or read
  secret files to learn their values. Use `setup`, `secrets set` or `pin set` with hidden input,
  or pass an owner-provided file path to the supported command. `secrets show` reports locations,
  not values. Never commit user configuration, pairing tokens, recordings or the bridge home.
- **Physical effects need informed consent.** Camera movement, looking, listening, recording,
  speaker output and device settings affect real people. Tell the people in the room before
  looking or listening. Use `--dry-run` where supported for development; inspect `--help` before
  an unfamiliar command. `live`, `realtime` and `companion` can open devices or providers;
  `--dry-run-body` only suppresses head movement, and `live --mute` still looks, listens and moves.
  Owner-approved live tests remain valid within their agreed devices, actions and budget.
- **Keep unauthenticated services private.** Never expose RTSP, ONVIF, go2rtc, STT, Ollama or the
  home panel to the internet. Changing their LAN exposure needs an explicit request.
  An authorized companion deployment may expose its authenticated endpoint through HTTPS/WSS;
  see [SECURITY.md](SECURITY.md). Do not expose its supporting camera/relay ports.
- **Preserve consent and data boundaries.** Home face/voice recognition and persistent memories
  belong to enrolled people who enabled them. Unknown or uncertain people are guests: do not
  retain their biometric templates or link them across visits. Filming may use a willing subject's
  session-only reference under the companion's consent flow. Respect per-person and per-place
  switches, access to memories and deletion. Only the recognized owner may reach other places;
  if the owner has configured a PIN, verify it for that conversation. Do not weaken these checks for a test or a prompt.
- **Keep capture and sharing explicit.** Images and sound clips are retained only under the
  owner's enabled features; house panoramas can contain people until replaced. Selected AI
  providers receive only the input needed for their work; enabled alerts send short texts,
  not pictures. See [the home guide](docs/home-guide.md) and [companion guide](docs/companion.md)
  before changing those flows.

## Development

- Use US English in code, identifiers and comments. Follow the existing localization system for UI translations.
- Fail fast with actionable `ConfigError` messages for configuration errors and `RuntimeError`
  for runtime failures. Do not add silent fallbacks, automatic retries or legacy compatibility.
  A new recovery path needs a concrete reason and the owner's approval.
- Prefer a small, complete implementation with clear responsibilities. Reuse existing services
  when they fit. Do not add speculative abstractions or weaken product behavior to make tests pass.
- Shared capabilities belong in the engine. Product packages use `opticnerve.products`;
  the engine must not import product packages. Product names, personas, user-facing brand text,
  app languages and app-specific help come from the product profile. Comments and regression
  tests may name the products they explain. `tests/test_boundaries.py` checks import direction.
- Import optional dependencies lazily and use `proc.uv_sync_hint` for install guidance
  (`uv sync --inexact --extra <name>` preserves other installed extras).
- Test the affected behavior first. Add focused regression coverage for real failures, then stop
  when the relevant checks pass. Broaden checks for shared changes or unresolved failures, not
  for every documentation edit. Offline tests may use localhost sockets; never use real hardware,
  external providers or the operating system's keyring. Use `tests.helpers.temp_home` and
  `FakeKeyring` for isolated state.
- Standard engine checks: `uv run ruff check opticnerve tests` and
  `uv run python -m unittest discover -s . -p "test_*.py" -t .`.
  Format only the files being changed. Report simulated and real-device validation separately;
  do not claim an untested recording or conversation works.
- Safe entry points include `--help`, `doctor` without `--live`, and `secrets show`.
  For installation and MCP setup, use the README and home guide rather than inventing commands.

## Code map

- `opticnerve/commands/`, `cli.py`, `config.py`, `paths.py`: CLI, configuration and bridge-home paths.
- `body.py`, `ptz.py`, `pocket.py`, `media.py`, `speaker.py`: devices, movement and media.
  PTZ movement must stop in `finally`; a camera-specific operation takes its camera explicitly.
- `companion/`: phone/Pocket server, web client, tools and wire contract.
- `live.py`, `pet/`, `mind/`, `hub.py`, `panel/`, `games/`: home behavior and local controls.
- `people.py`, `memory.py`, `store.py`, `talk.py`, `places.py`, `pin.py`: identity, memory and access.
- `brains/`, `realtime/`, `voice.py`, `stt.py`: provider integrations.
- `products.py` and `data/`: product profile contract and packaged content.

User state lives outside the repository in the **bridge home**, shown by `opticnerve doctor`.
Use `--home PATH` or `OPTICNERVE_HOME` to select an isolated home. Camera profiles keep their
own runtime/house data; conversations and facts are scoped to their place.
