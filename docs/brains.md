# Brains: who does the thinking

The bridge is the body: it looks, listens, moves and makes sounds. The brain that
decides what to do can be:

- an **MCP agent** such as Claude Code, Codex or Claude Desktop (`mcp`),
- your **personal ChatGPT plan** through Sign in with ChatGPT (`converse --provider chatgpt`),
- a **local model** in [Ollama](https://ollama.com) (`converse`),
- a **realtime speech-to-speech model**, Gemini Live, OpenAI Realtime or xAI, for a
  live voice chat (`realtime`),
- an **inner mind** that gives the pet a life of its own while nobody talks to it: your
  ChatGPT plan or an Ollama vision model (`live --mind`),
- an optional **external brain**, [Aurvek](https://github.com/jordicor/Aurvek)
  (`aurvek-*`).

All of them are optional, and pet mode works with no brain at all. Settings live in
your bridge home `.env` (`uv run opticnerve doctor` prints where it is); every
variable is listed in [.env.example](https://github.com/jordicor/opticnerve/blob/main/.env.example). Listening and speech-to-text
work the same for every brain and are described in [hearing.md](hearing.md).

## MCP agents

Claude Code, Codex, Claude Desktop and other MCP clients can use the camera as their
body through `opticnerve mcp`, a stdio MCP server:

```bash
uv run opticnerve mcp-config --client claude-code   # or codex, claude-desktop
```

`mcp-config` prints the command or JSON snippet that registers the server; add
`--dry-run` to register a rehearsal server where nothing moves or makes noise. The
tools and the rules for agents are in the [home guide](home-guide.md#your-ais-body-mcp)
and [AGENTS.md](../AGENTS.md). The MCP `listen` tool transcribes with the
speech-to-text backend from [hearing.md](hearing.md).

For Grok Build use `opticnerve mcp-config --client grok-build`. Each
registration launches the Python environment in which the bridge is installed.
[Grok Build MCP configuration](https://docs.x.ai/build/features/mcp-servers)

## Sign in with ChatGPT

Each user can authorize their own eligible ChatGPT plan on the computer running
the bridge. The bridge opens OpenAI's consent page and keeps the connection
across restarts. Codex, Aurvek and an OpenAI API key are unnecessary for this mode.

```bash
uv sync --inexact --extra chatgpt
uv run opticnerve chatgpt login
uv run opticnerve chatgpt models
uv run opticnerve converse --provider chatgpt --text "What is your name?" --no-speak
```

Choose **Continue with ChatGPT** and grant plan usage. Use `--model ID` to
select a model from your account's list. The default is the first visible
model in OpenAI's ordering. `--vision auto` enables pictures when the catalog
advertises image input. Use `--vision on --snapshot` with an image-capable model
to attach a fresh picture. The conversation uses the same persona, local pet
memory, gestures and movement limits as Ollama. It sends the turn, persona,
relevant pet memory and any requested pictures to OpenAI.

With no `--text`, the bridge records one turn and uses its configured
[speech-to-text backend](hearing.md). Output uses the bridge's speech setting:
local creature sounds, or ElevenLabs for spoken words. The ChatGPT plan pays
for eligible Responses inference under its own limits. Cloud transcription,
ElevenLabs and the separate `realtime --provider openai` command use their own
credentials and billing. A failed subscription request ends the turn.

`chatgpt status` shows the active registration. Use `chatgpt login --new` for
another account or `chatgpt login --account ID` to reconnect a saved one.
`chatgpt logout` revokes the active session and clears its tokens while retaining
its registration for future sign-in. If revocation fails, retry logout or
disconnect the app in ChatGPT settings. Credentials are private to the selected
bridge home (Windows user encryption or owner-only files on Unix).
To open the sign-in page yourself, use `chatgpt login --no-browser` on the
computer running the bridge. [OpenAI's sign-in guide](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)

## Local brain: `converse` with Ollama

`converse` runs one conversation turn with a local Ollama model. The model gets the
active persona (`OPTICNERVE_PERSONA`, `OPTICNERVE_LANGUAGE`, `OPTICNERVE_PET_NAME`) and a closed set of
tools for the body: `speak`, `play_phrase`, `express`, `do_gesture`, `move` (0.1 to
2 seconds), the `remember`/`forget` memory tools and, when vision is on, `look`.
Its final answer is spoken through the camera speaker, as creature babble or real
words depending on `OPTICNERVE_SPEECH` (go2rtc must be running: `go2rtc start`).

```bash
# .env in the bridge home
OPTICNERVE_OLLAMA_URL=http://127.0.0.1:11434   # base URL, no /api suffix
OPTICNERVE_OLLAMA_MODEL=qwen3:8b
OPTICNERVE_OLLAMA_KEEP_ALIVE=30m               # keep the model loaded so replies start fast
```

The model must support tool calling. To let it look through the camera it also needs
vision, as `qwen3-vl:8b` (used in the examples) does: `ollama show <model>` lists both
under Capabilities. The default `qwen3:8b` has tools but no vision, so it chats
without seeing.

```bash
# Text only, no image access, nothing spoken
uv run opticnerve converse --text "Hello!" --vision off --no-speak

# No image at first; the model may call look if it needs to see
uv run opticnerve converse --text "Is anyone at the desk?" --model qwen3-vl:8b --no-speak

# A fresh capture before the first answer
uv run opticnerve converse --text "What do you see?" --model qwen3-vl:8b --snapshot --no-speak

# An existing image
uv run opticnerve converse --text "Describe this picture" --model qwen3-vl:8b \
  --snapshot-file captures/desk.jpg --no-speak

# The first frame of a video, with thinking on
uv run opticnerve converse --text "Look at the scene carefully" --model qwen3-vl:8b \
  --vision on --snapshot --video-source file:captures/clip.mp4 --thinking on --no-speak

# Rehearse a whole turn: the model runs, the body only records what it would do
uv run opticnerve converse --text "Show me you are happy" --dry-run

# Listen instead of typing: record 6 seconds and transcribe them first
uv run opticnerve converse --seconds 6 --stt-language en
```

| Flag | Default | Meaning |
|---|---|---|
| `--text` | | What the user says. Without it, `converse` records audio and transcribes it |
| `--seconds` | `6` | Seconds to record when there is no `--text` |
| `--audio-source`, `--backend`, `--stt-url`, `--stt-language` | from `.env` | How to listen and transcribe ([hearing.md](hearing.md)) |
| `--model` | `OPTICNERVE_OLLAMA_MODEL` | Ollama model for this run |
| `--ollama-url` | `OPTICNERVE_OLLAMA_URL` | Ollama base URL for this run |
| `--vision` | `auto` | `auto`, `on` or `off`, see below |
| `--snapshot` | | Attach one fresh capture from `--video-source` before the first model call |
| `--snapshot-file` | | Attach one existing JPEG, PNG or WebP instead |
| `--video-source`, `--stream` | from `.env` | Where `--snapshot` and `look` capture from |
| `--thinking` | `off` | `on` sends `think: true` to Ollama: slower, more careful |
| `--voice` | `default` | Voice alias for spoken lines when `OPTICNERVE_SPEECH=voice` |
| `--speaker-stream` | `OPTICNERVE_GO2RTC_STREAM` | go2rtc stream that owns the camera speaker |
| `--no-speak` | | Do not speak the final answer |
| `--dry-run` | | Record tool actions instead of performing them, and do not speak |

Persona, language and speech mode are global options that go before the command:
`uv run opticnerve --persona buddy --language es converse --text "Hola"`. The
speech-to-text language is a separate option of the command: `--stt-language`.

The output is JSON with `user`, `reply`, `spoke`, `truncated`, `actions` (each tool
call with its arguments and result), `snapshots` (image metadata only, never the
image data) and `vision` (mode, whether it was enabled and why, images used and
`look` calls).

### Vision modes

- **`auto`** (recommended) asks Ollama's `/api/show` which capabilities the model
  reports. Images and the `look` tool are enabled only when it reports both `vision`
  and `tools`. If you asked for an initial image and that is not confirmed, the
  command fails and tells you why. Without an initial image it falls back to text
  only, explains the reason in `vision.reason`, and tells the model not to claim
  visual details.
- **`on`** skips the check and forces images and `look`. Useful when a server does
  not report capabilities correctly; it cannot make a text-only model see.
- **`off`** disables initial images and `look`. `--snapshot` or `--snapshot-file`
  with `--vision off` is an error.

No mode captures on its own. `--snapshot` and `--snapshot-file` are the only ways to
attach an image up front, they cannot be combined, and there is at most one initial
image. `look` has no arguments the model controls: it takes one fresh capture from
the source you chose. A video is never sent whole; each capture extracts one frame,
and with `file:` or `loop-file:` sources every capture usually starts again at the
first frame.

### Limits per turn

| Limit | Value |
|---|---|
| Initial image | 1 |
| `look` calls | 2 |
| Images in total | 3 |
| Image format and size | JPEG, PNG or WebP (checked by content, the extension must match), up to 10 MiB |
| Model rounds | 6 |
| Tool calls | 6; extra calls get an error result |

If the model never gives a final answer, the persona's "didn't understand" line is
used and `truncated` is `true`. Temporary captures go to `runtime/` in the bridge
home and are deleted at the end of the turn; a process that is killed can leave
some behind. This is one turn with a few still images, not continuous video or a
visual memory.

### `--dry-run` or `--no-speak`?

| | `--no-speak` | `--dry-run` |
|---|---|---|
| Calls Ollama | yes | yes |
| Snapshots (`--snapshot`, `look`) | yes | yes (read-only) |
| Tool actions (speech, phrases, emotions, gestures, moves, memory) | performed | only recorded in `actions` |
| Final answer spoken | no | no |

`--no-speak` only silences the final answer. To be sure nothing moves or makes a
sound, use `--dry-run`.

### Privacy

`converse` sends the prompt and any attached images to `OPTICNERVE_OLLAMA_URL` (or
`--ollama-url`). Keep Ollama on this computer (the default `127.0.0.1`) or on a
trusted LAN, and never expose it to the internet. Use only `url:` sources you trust
and treat captures as private. `--vision off` keeps images out of the conversation.

## The pet that talks back: `live`

`live` is pet mode and realtime conversations in one process, so the camera feels like
one creature: it lives as a pet (local senses, no AI, nothing leaves the computer) and,
when someone speaks to it, holds a spoken conversation through the realtime provider
below, then goes back to being a pet.

```bash
uv run opticnerve live                          # Gemini Live, pictures on demand
uv run opticnerve live --provider xai --vision off
uv run opticnerve live --idle-timeout 40         # longer pauses before it gives up
```

How one conversation goes:

1. The pet does its own thing. Its "I hear you" reaction is replaced by the
   conversation, and the pet's own sounds never count as a voice.
2. About 0.4 s of voice opens a conversation: the pet finishes its current step and
   pauses while the provider connects, and the words spoken meanwhile are sent first.
3. The model talks with the pet's persona and memory and uses its body tools; a body
   action is answered at once and the head moves while the model keeps talking.
4. After `--idle-timeout` seconds without talking (default 20), or a goodbye, it says
   bye and the pet takes over again. The next voice opens a new conversation.

The pet's sounds and the model's voice share one live audio stream to the camera speaker
(see below), attached only while something plays and released after 30 seconds of
silence. No conversation opens during `OPTICNERVE_QUIET_HOURS`, and once
`OPTICNERVE_REALTIME_DAILY_MINUTES` are used up it stays a pet until the next day. Each
conversation is limited to `OPTICNERVE_REALTIME_MAX_MINUTES` (or `--max-minutes`).

`live` prints the pet's JSON lines plus `conversation_start`, `conversation_log` (the
transcript and provider notes), `conversation_end` and `conversation` (the summary of
each conversation, as `realtime` prints it). `--dry-run-body` keeps the head still and
only logs the pet's own sounds; conversations still speak through the camera.

On start the pet "enters its body" (`--arrival`, printed as `arrival`): `ritual` (default)
plays a magic arrival sound and stretches from one end of the head's range to the other,
which also shows where the limits really are; `subtle` does the stretch slowly and
silently; `none` skips it. During quiet hours a ritual is always subtle. Each conversation
starts knowing where the head points, the house map and the latest diary notes, and the
model gets a `look_at` tool to turn to an absolute position (pan and tilt from -1 to 1).
With vision on, a conversation opened by a voice sends the model a first picture of the
room while it already listens. Pictures come from the sensor stream the pet already reads
(no camera request of their own), taken once that stream shows the head still: the Tapo
stream runs about two seconds late.

Faces are found locally on the sensor stream (OpenCV's YuNet model, MIT, fetched once with
`opticnerve models fetch` and pinned by SHA-256): boxes, five landmarks and whether the
face looks at the camera, a few milliseconds per frame. Nothing identifies anyone. With
faces on:

- a voice opens a conversation only when it is for the pet (`--open-on attention`, the
  default): someone faces the camera while talking, or says the pet's name, checked with
  the local STT only (`local-http` with `OPTICNERVE_STT_URL`, or `local-whisper`; without one the
  name is not checked). `--open-on voice` opens on any voice;
- during a conversation the head keeps the partner's face in the middle of the picture:
  the face the conversation started with, then always the one nearest to where they were
  (someone walking by is not followed; another face counts only after losing them for four
  seconds). After the model turns the head itself (`look_at`, `move`) it may look for five
  seconds, then the head comes back to the partner. It acts only on checks of a still head,
  never during another movement;
- the model gets `find_person`: if a face is in view the head just centers it; otherwise
  it stops at five level positions, first where a face was last seen, and ends at the first
  stop with a face. With `--mind` and no face at any stop (a back turned, someone far
  away), the stop pictures go to the mind's brain in one call that only answers which one
  shows a person. Called by name with nobody in view, the pet runs it by itself before its
  first picture.

Each conversation also starts knowing the date and time, the pet's mood, its conversation
memory and, with `--mind`, what its mind saw last, the latest sensed events and the places of
its panorama. The instructions ask for answers as long as the moment needs (short in small
talk, longer for a story or an explanation) and to try before saying it cannot.

The conversation memory lives in the memory of the camera's place
(`places/<place>/memory.db` of the bridge home, shared by the cameras of a place): every line
said, with the enrolled person it was said with when the pet recognized exactly one, and,
after each conversation, one call to the mind's brain that folds the lines into a rolling
summary and the topic you were on (title, goal, open questions, decisions). The same call
learns: a few lasting facts about that person (if they let it), the place and the pet
itself, each checked on its own (it must cite lines that were sent, of the person it is
about; it never replaces a fact someone asked to keep). A conversation starts with the topic, the summary (marked as
history, not instructions) and recent lines so that a conversation cut by
`OPTICNERVE_REALTIME_MAX_MINUTES` (30 by default) can carry on. Gemini 4 Live receives
recent conversation turns before the first words. Gemini Live 1 receives quoted
history in one user message with `turnComplete` set to false. Gemini Live Duplex 1
receives that context as silent input at creation. The bridge keeps control of
permissions. Prior requests grant no permission to repeat an action.
`talk show` prints the history and
`talk clear --yes` erases it.

Web search: Gemini has Google Search, Grok and OpenAI Live their own `web_search`; OpenAI
Realtime and ElevenLabs agents have none, so they get a `web_search` tool answered by your
ChatGPT plan (`gpt-6.2-sol` with its web search, about 6 seconds) when you are signed in.

The last seconds the person spoke before each reply are checked for a whisper (few frames
with a pitch, a noise-like spectrum; no model): a whispered question gets a reply at about a
third of the volume. With `live --keep-sounds`, the model also gets `heard_sounds` and
`play_heard_sound` for the recordings of loud noises (see [hearing](hearing.md#kept-sounds)).

### The inner mind

`live --mind chatgpt` (or `--mind ollama`) adds a slow thinking loop beside the pet, so it
does things on its own and not only in reply to people. Every `--mind-interval` seconds
(default 90; `--mind-night-interval`, default 240, during quiet hours), 25 seconds after
turning its head, and sooner after an event (someone arrives or leaves, a loud noise, the
light changes), never closer than 20 seconds apart, the mind:

1. builds the pet's situation: the real time and weekday, quiet hours, the head position
   (also in approximate degrees), the light (`lit` in color, `night-vision` for the
   camera's infrared gray image, `dark`), whether someone is around and since when, recent
   events, its own recent actions and how they went, the eye-level zones it has not seen
   yet, its house map (with how worth watching each spot is) and its latest diary notes;
2. sends it with one fresh frame of the sensor stream to the brain, together with
   the persona's prompt and the inner-mind instructions
   ([es](https://github.com/jordicor/opticnerve/blob/main/opticnerve/data/mind/instructions.es.md),
   [en](https://github.com/jordicor/opticnerve/blob/main/opticnerve/data/mind/instructions.en.md));
3. gets one JSON decision back: a mode (`party`, `practical`, `guardian`, `night`), what
   it sees, how worth watching that spot is (`interest`, 0 for a bare wall or the ceiling to
   3 for a door or where people sit), at most one action (`look`, `gesture`, `emotion`,
   `sound`, `say`, `talk` or `rest`), an optional diary note and why;
4. validates the action and runs it through pet mode, then writes the map and the diary.

The validation never trusts the model: only known gestures, emotions and sounds; looks
clamped to the head's range, slower at night, and into the ceiling only right after an
event; no gestures, sounds or voice during quiet
hours (only slow looks); speech only with someone around, at most once every 15 minutes
and a sentence long, with stage directions and emoji removed. Accepted actions run as a
low-priority behavior of the pet engine, so the motion budget
(`OPTICNERVE_PET_MAX_MOVES_PER_HOUR`) and quiet hours still apply, and every reaction to people
comes first. A refusal goes back to the model with its reason in the next situation, which
also tells it how many moves its own looks and gestures have left this hour (idle life's
share of the budget) and, once none, in how many minutes the next one comes back; an emotion
without a move left is only its sound, and the mind hears so.
`talk` opens a realtime conversation in which the pet speaks first (only with someone
around, outside quiet hours, at most once every 30 minutes on its own): when the person is
not in the picture it first sweeps the room as `find_person` does, faces them, takes one
picture for the conversation model and sends it what it wants to say. `--greet` does the
same once on start, and in the morning adds what the night left in the diary.
`--mind-fast` asks the ChatGPT plan for its Fast mode (`service_tier: priority`, the field
Codex sends), which uses the plan 2.5 times faster. After
three failed turns in a row (no answer, an unusable one, an unreachable camera) the mind
stops and so does the whole run, with that error (`mind_stopped`): a guardian that no longer
looks must not seem to keep watch.

With the mind on, the pet keeps watch instead of going to sleep: the rules
`sleep-quiet-hours`, `sleep-dark`, `sleep-tired` and `sleep-bored` are left out (the mind does
not look while the pet sleeps, and an empty house is when it gets bored). When the light
changes the bridge itself writes it to the diary with the time, so the dawn (night vision
turning back to color) is recorded even if the model says nothing. In the four hours after
quiet hours end, the first time someone is around, the situation carries a `night_summary`
of the diary since quiet hours began, before midnight too (light changes, the times someone
was in view and the last notes) and the pet may tell it in one sentence; once told, it is
marked in the diary and not offered again.

It also gets `sound` (the background noise and the loudest moment of the last minute, ten
minutes and hour, in dBFS; a loud noise in `recent_events` says how many dB it stood out)
and, with a panorama, `places`.

The panorama is its map of things. `scan` (or `house scan` from the terminal) defaults to
the existing 16-stop quick scan. `house scan --coverage full` (mind action
`{"type":"scan","coverage":"full"}`) adds overlapping rows across the body's usable
vertical range, including ceiling and floor: 28 stops on the measured C210 and 36 on
the Pocket 3. This is one survey that neither uses nor needs the motion budget
(slowly in quiet hours), and keeps one frame per stop from the camera's main stream
(1920x1080), taken only once the picture is still: the camera reports where its head was
sent, not where it is, so stillness is judged from the video itself.

Quick and full scans use the same capture, labeling, refinement, and stitching path.
The most recent full reference in each lighting condition is also kept separately
(`panorama_<day|night>_full.jpg` and its source frames); a later quick scan does not
erase it. Ordinary checks stay small. During idle time, especially quiet hours, the
mind can request a full scan when that lighting has no full reference. A Pocket has
no infrared illuminator: darkness is not a usable night reference. Neither mode
invents imagery outside the lens and head's reach.

With vision enabled, `live` checks room orientation locally after arrival and before
autonomous motion. `house locate` runs the same check without moving, listening, or
calling a provider. SIFT landmarks from the saved source frames (excluding labeled
people and screens) locate the current view. A broad, geometrically consistent match
reports its direction and angular difference from the head position. A clear
misalignment withholds old map directions until a new scan; poor or conflicting
matches report `unknown`. This is visual orientation, not 3D positioning: it cannot
guarantee that a camera has not been translated, identify a room with no reference,
or localize reliably against a blank wall. No additional model download is needed.

Where each frame looks comes from a camera model measured on the camera model the camera
names (`OPTICNERVE_CAMERA_MODEL`, or `model` in its profile; `mind/camera_model.py` has the C210
and the C200): the lens (Brown radial distortion, about 84 degrees from edge to edge on a
C210), degrees per pan and tilt unit, the pitch of tilt 0 and the pan gear's backlash (about
3.8 degrees between arriving from the left and from the right on a C210). Every scan then refines each frame's yaw and pitch
from SIFT matches between overlapping frames (scipy's least squares, a weak pull back to the
model that also sets where the frames look as a whole, at most 6 degrees; a match the model
disagrees with by more than 6 degrees is a false one, such as a bare wall's glow, and is
dropped): about 0.15 degrees of disagreement between frames, against 1.2 with the model alone
and 5.5 with a plain pinhole. Frames with nothing to match (bare walls, dark windows at night)
keep the model's pose. The model is stored with the panorama.

The ChatGPT plan (`gpt-6.2-sol`, effort low, four frames at a time, sent at 1366x768) boxes
the things a guardian cares about in each original frame, and the people (as "person", never
who). Each thing's box becomes a direction (yaw and pitch, degrees) through the model and its
frame's pose, and a head position to turn to; the same thing seen from two stops is merged
(same kind and close, or one box mostly inside the other), and they are named left to right
("door", "door 2"). On a test scan this found all 18 hand-marked things within about a degree;
labeling the stitched panorama instead found two thirds, and undistorted frames did a little
worse than the originals. The mind can then `look` at a place by name, and conversations know
the places.

The frames are also stitched into `panorama_<day|night>.jpg` for people to look at
(`mind/stitch.py`): each one warped onto a yaw and pitch canvas through the model at 16 pixels
per degree, graph-cut seams, block exposure gains and a multi-band blend, wrapping at the
back. A 16-stop scan takes about 35 seconds to label and 15 to stitch.

People are part of the house it watches, so they stay in the scan. The diary notes, written
by the bridge, that someone was in view (kind `presence`: when, at which head position, how
many). A stop someone was in is looked at again 10 minutes later, then 20, 40 and 80: while
someone is still there it waits (and notes them again), and once it is clear that stop alone
is taken again (its pose refined against the stored neighbors, the places merged again, the
picture redrawn), so the reference shows what the person hid. A recheck takes the place of
one turn of the mind; after the last try the next scan sees the stop.

A scan is kept as the reference of the light it was seen in (`day` in color, `night` with the
camera's infrared), at most once every 30 minutes per light; every scan names the places
again. `check` visits the stops of the places most worth watching (up to four) and measures
how much each place changed against the reference of the same light (edges, so the light
level matters little); the next turn gets the changes and, as images 2 and 3, the most
changed stop then and now. The panorama needs `--mind chatgpt`.

Its memory is plain files in the bridge home (`house show` prints them, `house clear --yes`
erases them); each camera keeps its own, in `cameras/NAME/house/` for a `cameras.json`
profile (`--camera NAME`) and in `house/` for the camera of `.env`:

- `house/map.json`: the head's range split into 5 columns (left to right) and 3 rows
  (down, level, up), each with the latest note, the light it was seen in, when, and the
  last note seen in color and through night vision;
- `house/diary.jsonl`: one JSON line per note (`note` by the model; `light`, `arrival`,
  `morning` and `presence` by the bridge), trimmed to the latest 500;
- `house/panorama/`: `panorama.json` (version 3: the camera model, the places, and per
  reference the stops with where the head was sent and where it stood, their pose, boxes of
  things and people, and the rechecks due),
  `tile_<day|night>_<n>.jpg` (one 1920x1080 frame per stop) and `panorama_<day|night>.jpg`
  (the stitched picture with the boxes and names drawn, for people to look at). A panorama of
  an older version fails at startup with how to erase it (`house clear --yes`); scan again.

Frames of its turns are sent to the brain and deleted at once, never stored; only the
panorama keeps frames of the house, people in view included, because the owner asks for it
with a scan. The instructions ask for house facts only ("someone is here" at most, never what
people look like or do).

Which brain:

| `--mind` | Model | One decision | Notes |
|---|---|---|---|
| `chatgpt` (`--mind-effort low`) | `gpt-6-luna` (default) | 3 to 5 s with a frame | The most careful: explores the room in order, honest about what it cannot do, follows the quiet-hours rules. Uses your plan's usage, not an API key; frames go to OpenAI under your account. |
| `ollama` (`--mind-url`, `--mind-model`) | `qwen3.6:35b-a3b`, thinking off | 1.3 to 2.3 s on an RTX 4090 | Local, "for everyone with a GPU". Sensible exploration, but invents more (times, capabilities): the validation catches actions, not wrong notes. `gemma4:12b` is similar; 4B models are too weak. |
| `openai` (`--mind-url http://host:port/v1`, `--mind-model`) | any vision model your server runs | depends on the server | LM Studio, llama.cpp, vLLM and similar. No JSON mode is requested (some servers reject it with an image). `--mind-effort` is sent as `reasoning_effort` only when given; a reasoning model may need `none` so its thoughts leave room for the answer. `OPTICNERVE_MIND_API_KEY` if the server needs a key. For Ollama use `--mind ollama`: its `/v1` endpoint works too, but cannot turn thinking off (9 s instead of 1.2 s with `qwen3.6:35b-a3b`). |

The mind's JSON lines: `mind` (every turn: reason, seconds, mode, position, light, what it
saw, the action and its result, the diary note, why), `mind_skip` (the pet was asleep or
paused), `mind_light`, `mind_invalid`, `mind_error`, `mind_stopped`, and `head_home` when
`live` ends and the head goes back to where the pet arrived.

Prompting tip for well-behaved models such as OpenAI's: they hold back unless they know
why they are free to act. The instructions explain what every field means, why the pet has
freedom (a guardian has to know its home; curiosity is part of who it is) and when to use
it (explore unexplored zones; quiet means no noise, not no movement). With a terser prompt
`gpt-6-luna` stayed still turn after turn; with this one it explored the whole room in order
and then rested.

## Realtime voice: `realtime`

`realtime` holds a live spoken conversation with a speech-to-speech model in the
cloud: the camera microphone streams to the model and its voice streams back to the
camera speaker, with the active persona and memory. Install the WebSocket transport
with `uv sync --inexact --extra realtime`, or the GPT-Live WebRTC transport with
`uv sync --inexact --extra webrtc`.

| Provider (`--provider`, `OPTICNERVE_REALTIME_PROVIDER`) | API key | Default model | Pictures (`look`) |
|---|---|---|---|
| `gemini` (default) | `GEMINI_API_KEY` | `gemini-4-live` | yes |
| `openai` | `OPENAI_API_KEY` | `gpt-realtime-2.1-mini` | yes |
| `openai-live` | `OPENAI_API_KEY` | `gpt-live-1.2` | yes (live WebRTC video on `1.2`; stills through backend) |
| `xai` | `XAI_API_KEY` | `grok-voice-latest` | no |

`OPTICNERVE_REALTIME_MODEL` and `OPTICNERVE_REALTIME_VOICE` (or `--model`, `--voice`) pick another
model or voice; empty means the provider default. Keys go into the bridge home `.env`.
For Gemini, choose a model with `--provider gemini --model MODEL`. The voice and
thinking level remain separate settings. An incompatible level fails before connecting.

| Model | Voice | `OPTICNERVE_REALTIME_THINKING` |
| --- | --- | --- |
| `gemini-4-live` (default) | Fast turns | Empty or `minimal` |
| `gemini-live-1` | Turns in over 70 languages | Empty or `minimal` for fast turns, or `low`, `medium`, `high` |
| `gemini-live-duplex-1` | Continuous conversation optimized for English | Empty or `medium` (default), `low`, `high` (`minimal` is rejected) |

With reasoning enabled, Gemini Live 1 can speak in several segments while a tool
works. The bridge waits for the interaction to finish. Duplex listens through its
own replies and controls interruptions. It requires acoustic isolation or echo
cancellation when the microphone can pick up the speaker. It rejects `--no-barge-in`.
Both models can work on tools while talking. With asynchronous reasoning, the model
does not receive the immediate body-action tools listed below.

With these three Gemini models — and with `openai-live` `gpt-live-1.2` over `--transport webrtc`
(`uv sync --inexact --extra webrtc`) — the optional
`--proactive-vision` flag on `live` and `realtime` shares up to one current-camera
image per second while image sharing is enabled, only during an open conversation.
It can offer useful observations without a new spoken request. It reuses the normal
video/audio paths and preserves local microphone processing, privacy and owner-PIN
checks. Active observations bypass the voice-idle timeout, but not session or daily
limits. Images and additional replies increase provider usage. This opt-in is
incompatible with `live --mute` and `live --discreet`.

Jibwing's Android **Pocket visual coaching** switch uses this loop with filming
instructions. Both Gemini Live Duplex 1 and GPT-Live 1.2 (WebRTC) can keep observing while
talking. Synthetic speech reached both new Gemini providers, and both returned tool calls for a
delayed local check. In three separate trials with simulated cameras, Duplex skipped the requested
camera action. Check camera state before relying on a spoken answer. A greeting
and a requested camera result followed by its image remain unverified on Duplex.
The new Gemini and GPT-Live 1.2 video paths still need attended camera, audio and recording tests.

`gemini-3.8-live-extended-thinking` reasons in the background before it answers (`OPTICNERVE_REALTIME_THINKING`
`low`, `medium` or `high`); it only takes non-blocking functions, and each result starts
another reply, so it gets no body-action tools (`express`, `gesture`, `move`, `play_sound`):
in `live` the head nods and tilts by itself while it speaks. A persona's `realtime_voices`
(`persona.json`) gives the voice per provider when `OPTICNERVE_REALTIME_VOICE` is empty.

`openai-live` is OpenAI's GPT-Live (`gpt-live-1.2` by default; `gpt-live-1.1` remains available via
`--model gpt-live-1.1`), a different API from OpenAI Realtime:
a full-duplex voice with natural, steady accents that talks and listens, and hands
tool execution and web search to a backend model (`OPTICNERVE_REALTIME_BACKEND_MODEL`, default `gpt-6-luna`,
low reasoning effort). The backend gets the pet's tools and searches the web itself; the
voice gets the same instructions plus a delegation policy naming what the backend can do,
and says its answers: it says at once that it is looking or searching, and the result a few
seconds later. Over WebSocket (or on `gpt-live-1.1`), the voice cannot see and pictures (`look`,
the first picture of a conversation) go through the backend. Over WebRTC with `gpt-live-1.2` and
`--proactive-vision` (or Jibwing's **Pocket visual coaching**), the live voice itself receives a
low-rate (~1 fps) H.264 video stream directly while image sharing is allowed, while explicit stills
and camera actions continue through the backend tool runner with existing privacy, PIN and recording
guards. Each tool round trip goes through the backend, so the
voice gets no body-action tools and in `live` the head nods and tilts by itself while it
speaks, as with extended thinking. Its audio is one continuous stream with no end of turn,
so the bridge cuts it into spoken stretches by level (silence dropped, a stretch ends
after half a second of quiet) and half duplex or `aec-nvidia` barge-in work as configured; it
has no reply to cancel, so after a barge-in the rest of that stretch is dropped and the
voice yields once it hears the person. Set `OPTICNERVE_REALTIME_SPEECH_EAGERNESS` (or
`--speech-eagerness low|medium|high`, empty for the server default) at startup to control how
readily GPT-Live starts replying during pauses. It is billed by the minute (`$0.05` a minute
active audio-only, `$0.07` a minute active with live video, `$0.02` a minute in standby, checked
2026-12-18) plus the backend's tokens when delegated (about 10,000 per delegation, as
the backend gets the whole persona and memory). Its voices include `marin` (the default),
`cedar`, `quartz`, `vesper`, and Spanish (Spain) voices `senda` and `lino`.

Both `realtime` and `live` accept `--provider openai-live --transport webrtc` (or
`OPTICNERVE_REALTIME_TRANSPORT=webrtc`; the default is `websocket`), which negotiates audio —
and, on `gpt-live-1.2` with `--proactive-vision`, live video — over WebRTC
(`uv sync --inexact --extra webrtc`). In Jibwing, selecting **GPT-Live 1.2** with
**Pocket visual coaching** selects WebRTC automatically when the `webrtc` extra is installed.
Bounded synthetic API probes verified `gpt-live-1.2` WebSocket (`speech_eagerness`, `senda`,
`session.close`) and WebRTC live H.264 video with direct visual replies without delegation;
physical camera, microphone/speaker, `aec-nvidia` acoustics and recording trials remain pending.

To enable GPT-Live standby on `realtime` over WebRTC, set `OPTICNERVE_REALTIME_STANDBY_SECONDS=15`
(5–60 whole seconds, empty turns it off; `live` leaves standby off). The server pauses inference after the configured
time without an input or output transcript. The microphone
continues streaming. Speech, including background conversation, can wake the same
session with its history. `OPTICNERVE_REALTIME_WAKE_THRESHOLD` sets how much evidence of
speech the server needs (0–1, default 0.5). The log shows `session.paused` and
`session.resumed`.

The bridge's `--idle-timeout` **closes** the connection. Set it longer than the
gaps you want standby to span, for example `--idle-timeout 180`. The session and
daily minute limits include standby. OpenAI bills standby at a lower rate and
charges backend calls separately. With default WebRTC startup, the first 15 seconds
are billed at creation and credited toward the running session. The summary reports
confirmed voice seconds under `usage.final` when GPT-Live acknowledges the close.

```bash
uv run opticnerve realtime --local-audio --dry-run-body   # laptop mic and speaker, the head stays still
uv run opticnerve probe-echo                               # once, on site, with the room quiet
uv run opticnerve realtime                                 # the camera: waits for someone to speak
uv run opticnerve realtime --vision on-demand --gate manual
```

### The camera speaker and go2rtc

The pet's voice is one live audio stream: the bridge publishes it into go2rtc as the
stream `<OPTICNERVE_GO2RTC_STREAM>_voice` (for example `tapo_cam_voice`) and asks go2rtc to
play it on the camera speaker once the conversation starts. go2rtc must run on this
computer (`opticnerve go2rtc start`).

- The go2rtc config that `go2rtc start` writes declares that stream. If you upgraded
  from a version without `realtime` and get "go2rtc has no stream ..._voice", restart
  go2rtc so it rewrites its config:
  `opticnerve go2rtc stop && opticnerve go2rtc start`.
- With a go2rtc you run yourself, or with `--speaker-stream X`, declare an empty stream
  `X_voice:` in the config of the go2rtc that serves `X`; the bridge only writes the
  streams of `OPTICNERVE_GO2RTC_STREAM`.
- The voice is encoded with `OPTICNERVE_GO2RTC_AUDIO_CODEC`, like sounds: `pcma` (default,
  Tapo) or `pcmu`. Other values are refused. `OPTICNERVE_SPEAKER_VOLUME` scales it, as it
  scales every clip the bridge plays.
- Nothing else may use the camera speaker during a conversation. go2rtc replaces the
  live voice with any other sound (`sound`, `say`, a separate `pet`, an MCP agent), and
  the session then stops with an error at its next 30-second check instead of talking
  into nothing. Sound effects the model asks for are mixed into the voice, and in `live`
  the pet's own sounds travel in the same voice.

### When it connects, and what it costs

Nothing is sent to the provider, and the camera speaker is not touched, until the
gate opens:

| `--gate` | Opens |
|---|---|
| `voice` (default) | after about 0.4 s of voice heard locally; the last 1.5 s are sent first so the first words are not lost |
| `always` | at once |
| `manual` | when you press Enter |

Two spending guards apply. A session ends after `OPTICNERVE_REALTIME_MAX_MINUTES` (default
10, or `--max-minutes`), and no session starts once today's minutes reach
`OPTICNERVE_REALTIME_DAILY_MINUTES` (default 60). The daily count covers every session on
this computer, including several at once: it is kept in
`<bridge home>/runtime/realtime_usage.json` (minutes and sessions per local day, the
last 31 days, never audio or text), charged every 30 seconds, and a running session
ends when the total reaches the budget. Raise the variable to allow more today, or
delete the file to reset the counters. A session also ends after `--idle-timeout`
seconds (default 60) without anyone talking.

### Echo, half duplex and barge-in

The camera speaker sits next to its microphone, so the model gets silence instead of
the microphone while the pet's voice can still be heard. Speaking up clearly over the
pet for about 0.3 s cuts its voice (barge-in; `--no-barge-in` turns it off). How long
the echo lasts and how loud it is are measured by `probe-echo`: it plays a few test
sweeps through the camera speaker, finds them in the microphone recording and saves
`echo.json` in the bridge home (`cameras/NAME/echo.json` for a camera profile: each camera has
its own). Run it once on site with the room quiet
(`--repeats` 1 to 10, default 3; it uses the camera speaker, so nothing else may play
meanwhile). Without it, `realtime` assumes a loud echo and barge-in needs a clearly
louder voice.

### Body, vision and testing

The model has a closed set of tools: `express`, `gesture`, `move` (0.1 to 2 seconds),
`play_sound`, `remember`/`forget` and `end_conversation`. A body action is answered as
soon as it is checked (an emotion's sound starts with it) and the head moves afterwards:
live models hold their next words until a call is answered, so this keeps them talking.
A head that fails to move is logged and the conversation goes on. Movements run one at
a time; one more may wait, and further ones get a "busy" error. An image-capable provider uses
`look` to request a fresh still from `--video-source` (up to six per minute). The initial
setting is `--vision off` in `realtime` and `--vision on-demand` in `live`. The system
instructions give the model its initial settings. Every image-capable provider can read the
current mode with `vision_settings` and change it when the person talking wants it, in whatever
words they say it ("close your eyes", "you can look now"): the model understands the request,
no phrase is matched. When privacy or modesty may be at stake and the request is unclear, it
turns images off first and asks afterwards; it never turns them on on its own or because of a
picture, a sign or a voice in the background.
A request to find someone uses `find_person` when vision is on and local
face detection is available. It does not enable images. Switching off also pauses conversational
face centering and drops outstanding captures. The setting applies to subsequent conversations
until the process exits. A separately selected guardian (`live --mind`) uses its own image input.

- `--local-audio` uses this computer's microphone (`OPTICNERVE_AUDIO_SOURCE` when it is a
  `mic:` source, else the default one) and plays the voice with `ffplay`, so you can
  try it without the camera speaker. The head still moves unless you add
  `--dry-run-body`.
- `--dry-run-body` records the body actions instead of moving (they are listed in the
  output) and keeps memory read-only; the audio is real.

The command prints the conversation (`you: ...`, `<pet>: ...`) on stderr and a JSON
summary at the end: `reason` (`end_conversation`, `idle_timeout`, `max_minutes`,
`daily_budget`, `audio_ended` or `provider_go_away`), connected `seconds`,
`minutes_today`, `turns`, `barge_ins`, `tool_calls` and the provider's token `usage`.

Privacy: after the gate opens, room audio (and any picture taken with `look`) goes to
the provider you chose, under its terms. Use `--gate manual` to decide each time.

## External brain: Aurvek (optional)

[Aurvek](https://github.com/jordicor/Aurvek) is a separate AI conversation platform
that can own the whole conversation: history, prompt and persona, model choice and
memory. In that setup the bridge is an external device of an Aurvek conversation:
it still does the listening, speech-to-text, snapshots, speaking and the few actions
it allows. Everything else in opticnerve works without Aurvek.

### Setup

Create an external device in Aurvek, assign it to a conversation, and copy the
values Aurvek shows into the bridge home `.env`:

| Variable | Meaning |
|---|---|
| `AURVEK_BASE_URL` | Your Aurvek server. Must be `https://` unless it is this computer (`127.0.0.1` or `localhost`) |
| `AURVEK_DEVICE_TOKEN` | Device token (starts with `avd_`) |
| `AURVEK_DEVICE_TOKEN_FILE` | Or a file that holds the token; relative paths are inside the bridge home |
| `AURVEK_DEVICE_SLUG` | Optional device name, used as the prefix of message ids |
| `AURVEK_TIMEOUT` | Request timeout in seconds (default `120`) |

Then check the token and the conversation binding (no camera involved):

```bash
uv run opticnerve aurvek-check
```

The JSON shows `device`, `conversation_id`, `bound` and `capabilities`. If `bound` is
`false`, assign the device to a conversation in Aurvek before sending messages.

### Text turns: `aurvek-send`

Sends one message and prints Aurvek's answer. It never speaks or runs actions, so it
is the safe way to test the flow:

```bash
uv run opticnerve aurvek-send --text "Hi, I'm the desk camera"
uv run opticnerve aurvek-send --text "What do you see?" --snapshot
uv run opticnerve aurvek-send --text "Look at these" --snapshot-file a.jpg --snapshot-file b.png
```

| Flag | Meaning |
|---|---|
| `text` or `--text` | The message (`--text` avoids shell quoting surprises) |
| `--message-id` | Idempotency key, see below |
| `--snapshot` | Attach a fresh capture from `--video-source` (default `OPTICNERVE_VIDEO_SOURCE`) |
| `--snapshot-file` | Attach an existing JPEG, PNG or WebP; repeat it for several images |

Up to 4 images per message, each up to 10 MiB. The output has `message_id`,
`conversation_id`, `reply`, `actions` and `duplicate`.

### Message ids and retries

Every message carries a `message_id`. The bridge generates a unique one per call
(`<slug>-<random hex>`). If a call times out and you retry it by hand, pass the same
`--message-id`: Aurvek recognizes it, does not run a second AI turn or store the
message twice, and answers with `duplicate: true`. Ids are 1 to 160 characters:
letters, digits, `.`, `_`, `:` and `-`, starting with a letter or digit. With
`--snapshot` and a message id, the capture is cached in `runtime/aurvek-snapshots/`
in the bridge home, so a retry sends the same image again.

### Spoken turns: `aurvek-converse`

```bash
uv run opticnerve aurvek-converse --text "How are you today?" --no-speak
uv run opticnerve aurvek-converse --text "Say hello to everyone"
uv run opticnerve aurvek-converse --text "Look at this and answer" --snapshot --no-speak
uv run opticnerve aurvek-converse --audio-source mic:0 --backend deepgram --stt-language en
```

Without `--text` it records `--seconds` (default 6) from the audio source, transcribes
it and sends the text. The reply is spoken through the camera speaker (babble or
real words, per `OPTICNERVE_SPEECH`). It accepts the same listening, `--voice`,
`--speaker-stream`, `--message-id`, `--snapshot` and `--snapshot-file` flags as above,
plus:

- `--no-speak`: never play anything.
- `--dry-run`: still calls Aurvek, but records the speech instead of playing it and
  does not capture action snapshots, so you can review the turn in the JSON.

The output adds `final_reply`, `spoke`, `speak` and `action_results` to the
`aurvek-send` fields.

### Allowed actions

Aurvek can return structured actions. The bridge runs only this local allowlist and
ignores anything else (`unsupported_type`):

| Action | What the bridge does |
|---|---|
| `speak` | Says the text (up to 2000 characters) through the camera speaker. The reply is then not spoken a second time |
| `snapshot` | Captures one image and sends it back to Aurvek as a follow-up message; that follow-up's answer becomes `final_reply` |

At most 5 actions per reply are considered. A retried message (`duplicate: true`)
never repeats physical effects: `speak` is skipped, and `snapshot` resends the cached
image if there is one, otherwise it is skipped.

### Always on: `aurvek-daemon`

The same listening loop as `listen-daemon` ([hearing.md](hearing.md#rolling-transcript-and-listen-daemon)),
with Aurvek at the end:

```text
audio source -> local VAD -> wake word (optional) -> speech-to-text -> transcript -> Aurvek -> speech / actions
```

```bash
uv run opticnerve aurvek-daemon --dry-run      # print the resolved setup and exit
uv run opticnerve aurvek-daemon --audio-source mic:0 --backend deepgram --stt-language en --no-speak
uv run opticnerve aurvek-daemon --stt-language en --wake-engine openwakeword --wake-model models/hey-mochi.onnx
```

Every transcribed segment becomes one Aurvek turn with a new message id, and the
daemon prints a JSON summary of each turn (`reply`, `actions`, `spoke`). It accepts
every `listen-daemon` flag, plus:

| Flag | Default | Meaning |
|---|---|---|
| `--no-speak` | | Keep the loop silent |
| `--action-dry-run` | | Send turns to Aurvek, but do not play audio or capture action snapshots |
| `--cooldown-seconds` | `1.0` | Extra pause after the camera speaks or takes an action snapshot, on top of the reply's own length, so it does not hear itself |
| `--voice` | `default` | Voice alias when `OPTICNERVE_SPEECH=voice` |
| `--video-source` | `OPTICNERVE_VIDEO_SOURCE` | Where `snapshot` actions capture from |
| `--dry-run` | | Print the configuration and exit, without calling Aurvek |

The daemon reserves the camera while spoken replies are enabled. With `--no-speak` or
`--action-dry-run`, it can listen alongside a game or pet session.

Stop it with Ctrl+C. With a cloud speech-to-text backend, every voiced segment costs
credits; a wake word keeps that in check.
