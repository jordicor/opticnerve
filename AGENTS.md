# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, ...) that install,
use or develop **opticnerve**: a CLI and MCP server that gives an AI a cute
body inside a pan-tilt Wi-Fi camera (tested with TP-Link Tapo C210 and C200).

Read `README.md` for the human-facing overview. This file is the short, exact version.

## Golden rules

1. **Never ask the user to paste passwords, API keys or tokens into the chat.**
   Secrets go into files the human writes (see "Installing for a user"), or the
   human runs `opticnerve setup` or `opticnerve secrets set NAME` themselves,
   which ask with hidden input. Do not read the bridge home `.env` or password files to
   learn a value: `secrets show` says where each secret is kept, never the value.
2. **Physical side effects are real.** These commands move the camera head or make
   sound in someone's home: `move`, `scan`, `patrol`, `preset-goto`, `gesture`,
   `express`, `say`, `sound`, `babble`, `phrase`, `send-audio`, `play-music`,
   `pet`, `hatch`, `pet-wake`, `game red-light`, `game statues`, `converse` (without
   `--dry-run`), `live` and `realtime` (they always speak, except `live --mute`, which never makes a sound but moves the
   head and answers a voice with it; `--dry-run-body` only keeps the head still; `live --place`
   drives every camera of that place, and a conversation with the owner may turn a camera of another place),
   `aurvek-converse`/`aurvek-daemon`, `privacy`, `led`, `probe-latency`, `probe-echo`,
   `house scan` (turns the head around the room) and `heard play`.
   `live` starts with an arrival stretch (`--arrival none` skips it), and `live --mind`
   also turns the head on its own, sends one camera frame every few minutes to the
   chosen brain and may open a conversation itself (`--greet` does it on start). A voice
   opens a conversation only when someone faces the camera or says the pet's name
   (`--open-on voice`: any voice), and the head then follows that face. With the home panel
   on (`live --panel`, the default of a product that has one), paired devices on the local
   network can also turn the head, switch modes and start games.
   Use `--dry-run` where available, and tell the people in the room before you
   listen (`listen`, `hear`, `listen-daemon`) or look.
3. **Read-only and safe to run any time:** `--help`, `doctor` (without `--live`),
   `gesture-list`, `persona-list`, `emotion-list`, `sound-list`, `phrase-list`,
   `behavior-list`, `game list`, `camera-list`, `source-list`, `mic-list`, `panel devices`, `memory show`, `memory search`, `house show`, `talk show`, `heard list`, `people list`, `models list`, `transcript`,
   `go2rtc status`, `mcp-config`, `secrets show`, `pin status`, `audio-processing` (without a mode).
4. **Local network only.** Never expose RTSP, ONVIF, go2rtc, the STT server, Ollama or the
   home panel to the internet, and never set `OPTICNERVE_GO2RTC_LAN=true` unless the user asks.
5. **Guardian of the house, friend of its people, with their consent.** As a guardian the
   pet keeps the house (the light, the dawn, a loud noise, a lamp left on) and tells the
   people of the place from strangers; as a pet it keeps its people company and learns about
   them and about itself. It may turn to and look for whoever talks to it or calls it. It may
   recognize, remember and follow around only people who enrolled themselves and allowed each
   of those: the owner, and members of a place such as family. An uncertain match, and anyone
   else, is a guest: a stranger's face or voice is compared on this computer and dropped,
   never kept or linked across visits ("someone I don't know was here at 03:12" at most).
   Face and voice templates and memories stay on this computer; every person can see and
   delete theirs, and each capability can be switched off per person, per place or for all.
   What the pet knows about a person it tells only to that person and the owner, and what is
   said or seen in one place stays there: through its bodies, only the recognized owner
   reaches another place (and, with a PIN set by `pin set`, only after saying it in that conversation;
   never ask the user to tell you the PIN: they type it into `pin set` themselves). Nothing leaves the computer except what the brain, voice or hearing
   provider the owner chose needs for its work and the short alert texts the owner turned on (Telegram,
   never pictures), and images of people are kept only where the
   owner turned that on. The house map, diary and panorama (`house/` of each camera) hold
   house facts. The panorama keeps frames of the house because the owner turned it on
   (`house scan`, or `live --mind chatgpt` without `--no-house-scan`); it watches the whole
   house, so people in view stay in it until a clear look at their stops or the next scan
   replaces them. The diary notes that someone was in view (when, where, how many, and who
   among the people who allowed it), never what a stranger looks like or does.
   `live --keep-sounds` keeps clips around loud noises (never during a conversation with the
   pet, though a clip can catch voices in the room) only because the owner asks; each place's
   memory keeps what was said in conversations there.

## Layout

- `opticnerve/` — the package. `cli.py` builds the CLI from `commands/*.py`
  (each module has `register(sub)`). Core modules: `config.py`, `paths.py`
  (bridge home), `secret_store.py` (passwords and API keys: the `.env` or the operating
  system's keyring, `OPTICNERVE_SECRET_STORE`), `media.py` (ffmpeg sources), `ptz.py` (ONVIF, always stops in
  `finally`), `gestures.py`, `personas.py`, `expressions.py`, `sounds.py`
  (procedural audio, stdlib only), `voice.py`, `speaker.py` (go2rtc),
  `body.py` (persistent speaker queue and sensor streams, `RecordingBody` for
  offline runs), `pet/` (behavior engine; `faces.py` YuNet faces and ArcFace recognition of enrolled
  people, `pictures.py` frames
  from the stream, `hearing.py` sound levels, whispers and kept clips), `models.py` (pinned
  model files, `models fetch`), `people.py` (enrolled people: `people add` with their consent,
  owner and members of places), `games/`, `store.py` (the SQLite files of the memory: one per person,
  place and the pet), `memory.py` (facts, who may hear them, remember/recall/forget, learning, the nightly sleep),
  `talk.py` (the conversations of a place), `hub.py` (the cameras of a place in one `live --place`: which one
  answers a voice, a conversation that follows its person to another camera, the mosaic of all of them),
  `places.py` (the owner's other places: looking at their cameras and turning one, `reachable`),
  `pin.py` (the owner's spoken PIN before look_everywhere and look_at_place: its hash, the wrong tries),
  `pinpad.py` (the keypad window to type that PIN instead, in a process of its own),
  `panel/` (the home panel that `live --panel` serves: `control.py` the contract with live, `live_control.py`,
  `server.py` HTTPS and the API of `docs/panel.md`, `devices.py` pairing, `home.py` people and settings, `web/` the page),
  `brains/` (Ollama, Aurvek), `realtime/` (Gemini, OpenAI, xAI and ElevenLabs Agents voice adapters), `live.py` (pet + conversations),
  `mind/` (the inner mind of `live --mind`: `loop.py` validates and runs each decision,
  `brain.py`, `house.py` map and diary, `panorama.py` scan, places, rechecks and checks,
  `camera_model.py` lens and head geometry and per-scan pose refinement, `stitch.py` the
  panorama picture, `arrival.py`), `mcp_server.py`.
- `opticnerve/data/` — packaged gestures, behaviors, persona packs and the
  inner-mind instructions (`mind/instructions.<lang>.md`).
- User config and state live in the **bridge home**, never in the repo:
  `opticnerve doctor` prints it. Override with `--home PATH` or `OPTICNERVE_HOME`.
  Several cameras are profiles in `cameras.json` there, picked with `--camera NAME`; each keeps
  its own house (`paths.camera_dir()`: `cameras/NAME/`), body lock and transcript
  (`paths.camera_runtime_file`), sits in a `place` whose memory holds the conversations and
  facts of that place (`places/<place>/memory.db`), watches a `room`, and names its `model` (C210, C200)
  for the measured lens and head (`mind/camera_model.py` MODELS). Cameras run at the same time: one
  `go2rtc start` serves every camera's streams (`speaker.relay_cameras`), and `live --place NAME` runs
  every camera of a place in one process, so every camera-bound path takes its camera explicitly. ONVIF requests always go to the
  configured host and `onvif_port` (`ptz.onvif_camera_class`), so a camera behind a port forward works.

## Installing for a user

Prerequisites: [uv](https://docs.astral.sh/uv/) and ffmpeg 5.1 or newer on PATH
(Windows: `winget install --id Gyan.FFmpeg -e`; macOS: `brew install ffmpeg`;
Debian/Ubuntu: `sudo apt install ffmpeg`).

```bash
git clone <repo-url> && cd opticnerve
uv sync --extra vision --extra mcp          # add --extra native for privacy/LED, --extra realtime for voice chat
uv run opticnerve doctor                # shows the bridge home and what is missing
```

The human must do these steps (you cannot):

1. In the Tapo app: camera → Settings → Advanced Settings → **Camera Account**
   (user + password). Some firmware also needs Me → Third-Party Services →
   **Third-Party Compatibility** enabled for native features.
2. Either run `uv run opticnerve setup` interactively, **or** write the camera
   password (and optionally the TP-Link account password, needed for the speaker)
   into two small UTF-8 text files outside the repository, such as
   `~/camera.pass.txt` and `~/tplink.pass.txt`, and give you only their paths. Then:

```bash
uv run opticnerve setup --non-interactive --host 192.168.1.50 --user CAMERA_USER \
  --password-file ~/camera.pass.txt --cloud-password-file ~/tplink.pass.txt \
  --language en --persona kawaii --pet-name Mochi
uv run opticnerve doctor --live --json   # every check has an id, a status and a fix
uv run opticnerve go2rtc install && uv run opticnerve go2rtc start
uv run opticnerve models fetch           # YuNet faces (232 KB, MIT) and ArcFace recognition (buffalo_l, 289 MB download, non-commercial license), SHA-256 pinned
uv run opticnerve sound hello            # first sound through the camera
```

Ask the human to delete the password files after setup (the values are now in the
bridge home `.env`). Add `--secret-store keyring` (and `--extra keyring` to `uv sync`) to
keep them in the computer's own password store instead (Windows Credential Manager, macOS
Keychain, a Linux desktop keyring). Runtime credentials such as `runtime/companion.token`
can still live in the bridge home: protect it and its backups. A headless Linux machine
without a keyring uses the default, `file`. Later: `secrets set NAME --file
PATH` saves one secret, `secrets move --to keyring|file` moves them all.

Hearing is optional. `opticnerve setup --hearing` configures speech without
accessing the camera. The local option recommends a multilingual model and tests
an included clip on CPU or NVIDIA GPU. Use `setup --hearing --non-interactive`
when the user wants the recommended local model installed, downloaded and tested.
Cloud and remote server setup check connectivity without sending audio by default.

## Using the camera as your body (MCP)

```bash
uv run opticnerve mcp-config --client claude-code   # or codex / claude-desktop
```

Tools: `look` (returns an image), `move`, `gesture`, `express`, `say`, `play_sound`,
`play_phrase`, `listen`, `ptz_status`, `list_presets`, `goto_preset`, `stop`, `sleep`,
`wake`, `status`, and memory tools. Names of gestures, emotions, sounds and phrases
are enums in the tool schemas: use only those. Start with `status`. Prefer `express`
over raw moves. Keep spoken lines short. Run the server with `--dry-run` to rehearse.

## Developing

- Code, identifiers, strings and comments in US English. Fail fast: `ConfigError`
  with an actionable message for user/config mistakes, `RuntimeError` for runtime
  failures; no silent fallbacks, retries or compatibility shims.
- Optional dependencies are imported lazily with an install hint from
  `proc.uv_sync_hint` (`uv sync --inexact --extra <name>`: plain `uv sync` is exact
  and would uninstall the other extras).
- Tests: `uv run python -m unittest discover -s . -p "test_*.py" -t .`
  They never touch hardware, the network or the operating system's keyring; use
  `tests.helpers.temp_home` (pass it a `FakeKeyring` to test the keyring store).
- Lint/format: `uv run ruff check opticnerve tests` and `uv run ruff format opticnerve tests`.
- Code under `opticnerve/` and `tests/` never names a product built on the engine
  (`tests/test_boundaries.py`). A product brings its name, its app's menus and languages, its AI's
  instructions and its guide (`help`, looked up with `app_help`, `companion/app_help.py`) in its
  profile (`products.ProductProfile`).
- Develop without a camera: `--video-source loop-file:clip.mp4`,
  `--audio-source loop-file:voice.wav`, `--dry-run` (uses `RecordingBody`).
- Never commit `.env`, profiles, password files, captures or anything from the bridge home.
