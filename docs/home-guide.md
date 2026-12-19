# Opticnerve home guide

**Give your AI a cute little body.** opticnerve turns an ordinary pan-tilt Wi-Fi
camera into a desk pet that looks around, nods, giggles, sneezes, chirps in its own
creature voice, plays party games with you and, when you want, talks with a real AI
brain behind it.

<!-- DEMO VIDEO: link to the YouTube demo goes here -->

Tested with the **TP-Link Tapo C210** and **C200**, inexpensive indoor cameras. Other Tapo
pan-tilt cameras should work too; see the [hardware guide](hardware.md).

On Windows, the **DJI Osmo Pocket 3** can also provide the eyes, microphone, and
gimbal over USB, with a Tapo camera as its speaker. It uses the same live conversations,
guardian, room maps, and MCP tools, plus a body-specific digital detail inspection tool.
See [Pocket 3 setup and limits](pocket3.md).

This branch also contains an experimental [Pocket companion](companion.md):
free conversation, USB or Wi-Fi video and framing, and native recording, ActiveTrack
target selection, and FT (Selfie) settings over Wi-Fi, with a browser audio client
or an Android cellular gateway. Android USB uses
the app's own UVC driver; no separate USB camera app is needed. The guide distinguishes
implemented features from completed hardware tests.

[Español](home-guide.es.md) · [For AI agents](../AGENTS.md) · [Hardware](hardware.md) ·
[Hearing](hearing.md) · [Brains](brains.md) · [Customizing](customizing.md)

> **Unofficial fan project.** Not affiliated with, endorsed by or supported by TP-Link.
> "Tapo" is a trademark of TP-Link, used here only to say which cameras work.
> It uses the camera's standard local interfaces (RTSP, ONVIF) plus the open-source
> [go2rtc](https://github.com/AlexxIT/go2rtc) and [pytapo](https://github.com/JurajNyiri/pytapo)
> projects, and does not use TP-Link's cloud.

## What it can do

- **Body language.** Nearly 30 head gestures (yes, no, giggle, shy peek, sneeze,
  dizzy, periscope, dramatic gasp...) and a closed table of emotions that pair a
  gesture with a sound. Expressive gestures always return to where they started.
- **Its own voice, no API key needed.** Cute procedural sounds and "babble" (think
  Animal Crossing) generated locally, with a voice that is unique to your pet's name.
  Switch to real words with ElevenLabs text-to-speech whenever you like.
- **Personalities.** Four persona packs, in English and Spanish:
  `kawaii` (very cute and cheerful, passionate about its hobbies: bubbly in small talk,
  detailed and sincere when something excites it), `buddy` (chatty and cheeky),
  `serious` (a calm assistant without the cute stuff) and `guardian` (a small
  creature-robot that keeps the house: curious about its home, playful when you are
  around, sober when nobody is, silent at night). Make your own in minutes.
- **Live mode: a pet that talks back.** Leave it running: it lives as a pet and, the
  moment you speak to it, answers out loud in about a second through a realtime voice
  model (Gemini Live, OpenAI Realtime or GPT-Live, xAI, ElevenLabs Agents), nodding and chirping while it talks.
  When you stop talking it goes back to being a pet, until the next time.
- **An inner mind (optional).** With `live --mind`, a vision model (your ChatGPT plan or
  a local Ollama model) looks through the camera every few minutes and decides what the
  pet does on its own: it explores and maps its room, notices the light and the dawn,
  tells you in the morning what it saw, and keeps a small house diary for its next run.
- **Pet mode.** It feels alive without any AI model in the loop: it greets you when
  you come in, peeks at things moving at the edge of its view, gets bored and yawns,
  sneezes now and then, says good night when the lights go out, complains when you
  cover its eyes and is so relieved when you uncover them.
- **Party games**, judged locally by computer vision: *Red light, green light*
  ("Un, dos, tres, pica pared") and *Statues*.
- **Any brain you like.** Let Claude Code, Codex or Claude Desktop use the camera
  as their body through **MCP**, chat with a local **Ollama** model, try low-latency
  **realtime voice** (Gemini Live, OpenAI Realtime, GPT-Live, xAI, ElevenLabs Agents), or plug in an external
  brain such as [Aurvek](https://github.com/jordicor/Aurvek). All optional.
- **A memory that learns, with consent.** It keeps what you ask it to and, for the people
  who allow it, learns from conversations: about each person, each place and itself, as
  text on your computer. You can read, search, forget or wipe it any time.
- **Local first.** Video, audio and control stay on your network. Cloud services are
  used only if you turn them on (text-to-speech, speech-to-text, realtime models).

## Quickstart (about 10 minutes)

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), ffmpeg 5.1 or newer and git (Ubuntu 22.04's
ffmpeg 4.4 is too old: recognizing people needs `-fps_mode`).

| OS | ffmpeg |
|---|---|
| Windows | `winget install --id Gyan.FFmpeg -e` |
| macOS | `brew install ffmpeg` |
| Debian / Ubuntu | `sudo apt install ffmpeg` |

**1. Prepare the camera in the Tapo app.** Camera → Settings → Advanced Settings →
**Camera Account**: create a user and password (this is not your TP-Link account).
Giving the camera a fixed IP in your router makes life easier.

**2. Install and set up:**

```bash
git clone https://github.com/jordicor/opticnerve.git
cd opticnerve
uv sync --extra vision --extra mcp
uv run opticnerve setup
```

Optional extras add features: `native` (privacy mode and the status LED), `realtime`
(voice chat), `wake` (offline wake word), `local-stt` (speech recognition on CPU or
NVIDIA GPU), and `stt-server` (share that recognizer on your network). `uv sync`
installs exactly the extras you list each time, so name all the ones you use, e.g.
`uv sync --extra vision --extra mcp --extra native --extra realtime`.
To add one later and keep the others, use `--inexact`: `uv sync --inexact --extra native`
(as the install hints of `doctor` suggest).

`setup` finds the camera on your network, asks for the Camera Account (hidden input),
optionally your TP-Link password (only needed for the speaker, used locally), your
language, persona and the pet's name, and tests the connection. It also asks where to
keep the passwords: in your computer's own password store (add `--extra keyring` to
`uv sync`) or in a private file. See [Where your settings live](#where-your-settings-live).

Want your pet to understand you? Choose **On this computer** in the optional hearing
step. Setup shows one multilingual Whisper model for your hardware and its download
size. Press Enter to try the included voice clip. Setup saves your choice once the
model recognizes the instruction. You can also choose a network server or cloud
provider, or leave hearing for later. Run `uv run opticnerve setup --hearing`
to revisit this step on its own.

**3. Check everything and wake it up:**

```bash
uv run opticnerve go2rtc install     # small audio helper, downloaded and checksum-verified
uv run opticnerve go2rtc start
uv run opticnerve models fetch       # face models (289 MB): YuNet finds faces, ArcFace knows enrolled people (checksum-verified; licenses below)
uv run opticnerve doctor --live      # every problem comes with its fix
uv run opticnerve hatch              # its first moments in the world
uv run opticnerve express happy
uv run opticnerve babble "hello, nice to meet you"
```

From here on, `uv run opticnerve --help` lists every command.

### Let your AI agent set it up

Coding agents can install and drive the bridge for you: tell yours *"read AGENTS.md
and set up opticnerve for my camera"*. [AGENTS.md](../AGENTS.md) has the exact steps.
Your passwords never go into the chat: you either run `setup` yourself or write them
into two small files and give the agent only the file paths.

## Your AI's body: MCP

```bash
uv run opticnerve mcp-config --client claude-code   # or codex, claude-desktop
```

This prints the command or JSON snippet that registers the camera as an MCP server.
Run it in the terminal where `uv` works: the Claude Desktop snippet stores the full path
of `uv` (and, on macOS, your `PATH`, so the server finds ffmpeg). The agent then gets
tools such as `look` (a fresh photo), `gesture`, `express`, `say`,
`play_sound`, `listen`, `move`, `goto_preset`, `sleep`/`wake` and memory tools. Gesture,
emotion and sound names are fixed lists in the tool schemas, so the model cannot send
the motor anything weird. Rehearse with `mcp --dry-run`: nothing moves or makes noise.

## Personas, voice and sounds

```bash
uv run opticnerve persona-list
uv run opticnerve --persona buddy --language es phrase hello
uv run opticnerve sound-list
uv run opticnerve sound giggle
uv run opticnerve emotion-list
```

Set the defaults in your bridge home `.env` (`OPTICNERVE_PERSONA`, `OPTICNERVE_LANGUAGE`,
`OPTICNERVE_PET_NAME`, `OPTICNERVE_SPEECH`). With `OPTICNERVE_SPEECH=voice` and an ElevenLabs key, the
pet speaks real words; `phrase-build` pre-renders its lines so they play instantly.

The camera speaker only plays telephone-quality audio (8 kHz), so all sounds are
designed for that band. To make your own persona, gestures or behaviors, see
[docs/customizing.md](customizing.md).

## Live mode: the pet that talks back

```bash
uv sync --inexact --extra realtime
# put GEMINI_API_KEY (or OPENAI_API_KEY / XAI_API_KEY) in the bridge home .env
uv run opticnerve live
```

`live` runs pet mode and a realtime voice model together in one process. The pet does its
own thing with local senses; when someone speaks, it pauses and holds a spoken
conversation with its persona, memory, head and sounds. By default the voice model gets a
picture when the conversation opens and can request a fresh one. Use `--vision off` to
start with audio only. With Gemini Live or GPT-Live you can ask the pet to turn image
sharing on or off in your own words. Your setting carries over to the next conversation
in the same run. After `--idle-timeout` seconds without
talking (default 20) it says bye and is a pet again, ready for the next voice.

Gemini uses the configured model or `gemini-4-live` by default. Try
`live --provider gemini --model gemini-live-1` for voice turns in over 70 languages.
Choose `--model gemini-live-duplex-1` for continuous conversation optimized for English.
For OpenAI's full-duplex voice, use `live --provider openai-live` (`gpt-live-1.2` by default;
add `--speech-eagerness low|medium|high` to tune reply timing during pauses, or
`--transport webrtc --proactive-vision` with `uv sync --inexact --extra webrtc` for live video
observations). The [Pocket 3 USB body](pocket3.md) uses its microphone and a separate Tapo speaker.
Changing the voice model does not add the [Wi-Fi companion's recording controls](companion.md)
to USB webcam mode.

With any of the three Gemini Live models — or `openai-live` `gpt-live-1.2` over `--transport webrtc` —
add `--proactive-vision` to allow brief observations
from up to one current-camera frame per second during the conversation. Both Duplex and
GPT-Live 1.2 (WebRTC) can keep observing while they speak. Turning off image sharing pauses
observations. Quiet observation sessions remain open until stopped or their session or daily
budget is reached, so usage can be higher. This does not enable Guardian or games
and cannot be combined with `--mute` or `--discreet`.

Check actual camera state before relying on a spoken answer. Gemini Live Duplex 1 skipped the
requested action in three synthetic camera trials. Initial image delivery worked,
but an opening greeting and a camera tool result followed by its image remain
unverified with the provider. GPT-Live 1.2 WebSocket and WebRTC live video passed a bounded
synthetic API probe, while attended physical camera, audio and recording tests remain pending
for both the new Gemini models and GPT-Live 1.2.

- Room audio goes to the provider only during a conversation, which opens on a voice heard
  locally. Spending guards: `OPTICNERVE_REALTIME_MAX_MINUTES` per conversation and
  `OPTICNERVE_REALTIME_DAILY_MINUTES` per day; once the day's minutes are used up, it stays a pet.
- No conversations during `OPTICNERVE_QUIET_HOURS`.
- A Sign in with ChatGPT plan does not include realtime voice: OpenAI needs an API key.
  To keep watch on the plan alone, without a voice, see [`live --mute`](#silent-watch-live---mute).
- `OPTICNERVE_SPEAKER_VOLUME` (1 to 100) sets how loud it is; `OPTICNERVE_MIC_GAIN_DB` helps when it
  does not notice normal speech.
  During a live conversation, ask it to speak more softly or loudly: the voice level is
  saved for that camera's next runs. You can also ask it to turn with or without soft sounds.
- For a film or a quiet room, `live --discreet --open-on name` leaves out ambient sounds
  and idle movements, and opens conversations only when it hears its name (requires local STT).
  It still answers you aloud. `--discreet` cannot be combined with `--greet` or `--mute`.
- On start it "enters its body": a magic little sound and a stretch from one end of its
  range to the other (`--arrival subtle` does the stretch slowly and silently, `--arrival
  none` skips it). During quiet hours it is always silent.
- A voice opens a conversation only when it is for the pet (`--open-on attention`, the
  default): someone faces the camera while talking, or says its name (the name needs a local
  STT: `OPTICNERVE_STT_URL` or local-whisper). Chats in the room that are not for it open nothing;
  `--open-on voice` opens on any voice.
- It looks at whoever talks to it. Faces are found locally on every frame (YuNet, a few
  milliseconds each), and during a conversation the head keeps that
  person's face in the middle of the picture (not someone walking by), and comes back to
  them five seconds after looking at something else. It anticipates the stream delay from the person's
  recent movement and bridges a lost profile for up to two seconds, stopping if the video or head position
  is unreliable. If they are not in view, `find_person` turns around the
  room and stops at the first face (with `--mind`, its brain helps when no face shows, such
  as a back turned).
- It knows the people who enroll: `people add NAME` (the person looks at the camera, alone,
  for a few seconds; `--role owner` once, members by default, `--place` where they are at
  home; up to twice the samples are taken and the sharpest kept). `people add NAME --again` adds another
  look of them (the camera's night vision, glasses). Their face templates stay in `people/` of
  the bridge home; a conversation then starts knowing whom the camera sees, from the last
  keyframes of the camera's main stream (sharp across a living room, almost no work to
  decode), which vote: someone is recognized when clear in most of them and a margin ahead
  of anyone else enrolled (a parent and a child), "maybe" when the pet is not sure (it may
  ask, and tells nothing personal meanwhile); the same face twice (a mirror) counts once.
  Anyone else is a guest, and with only guests in view the conversations of the place stay
  out of it. `people list` shows them, `people delete NAME --yes` erases them with what they said to the pet;
  `"recognize_people": false` in a camera profile, or `OPTICNERVE_RECOGNIZE_PEOPLE=false` for every
  camera, turns it off.
- Each conversation starts knowing the time, its mood, what its mind saw lately, what was
  said in the last conversations (a conversation cut by its time limit carries on), where
  its head points and what it has seen around the house; it can turn to a spot with
  `look_at` and take a fresh picture with `look` (both instant: they read the video it
  already has). It can also search the web for the weather, the news or a fact it is unsure
  about: Gemini with Google Search, Grok with its own search, OpenAI through your ChatGPT plan
  when you are signed in.
- It remembers conversations: what was said lately word for word, a running summary of the
  older ones and the topic you were on, in the memory of the camera's place
  (`places/<place>/memory.db` of the bridge home, shared by the cameras of a place; `talk show`
  prints what the next conversation will remember, `talk clear --yes` erases it).
- It learns: with `--mind`, the call that folds a conversation into its summary also keeps a
  few lasting facts about the person it recognized (if they let it learn: the owner does by
  default, a member with `people add --learn conversation` or `people set NAME --learn
  conversation`), the place and itself. A conversation opens with what the people in view may
  hear: what a person shared or said only when everyone recognized is that person or the owner
  and nobody else is in view (a stranger, or a face too unclear to tell); what a member shared
  stays in the place they said it, the owner's goes everywhere. During the talk it can
  `remember`, `recall` (search older facts) and `forget` (the fact, its older versions and the
  lines it came from), each time for whoever is in view right then. Once a night, in the place's
  quiet hours (02:00-05:00 without them), it sleeps on it: with `--mind` its brain merges what it
  learned that says the same thing and archives what was passing; at most 60 learned facts of each
  person and place stay active, the rest stays searchable (`recall` brings one back). What
  someone asked it to keep is never touched; `memory sleep` does a night now. `OPTICNERVE_LEARN_FROM_TALK=false`
  (or `"learn_from_talk": false` in a profile) turns learning off.
- It answers a whisper softly: when the voice it just heard has no pitch (a whisper), its
  reply plays at about a third of the volume.
- `--keep-sounds` keeps a short recording of every loud noise (four seconds before and after,
  never during a conversation with the pet, though it can catch voices in the room) in
  `house/sounds/` for seven days (an older one is erased the next time any is read). Ask it in
  the morning whether anything happened at night and it can play them, only to people of the
  place it recognizes with nobody else in view; from the terminal, `heard list`,
  `heard play ID` and `heard clear --yes`.
- Each persona has its own realtime voice (Gemini: Kore for the guardian), so it always
  sounds the same; `OPTICNERVE_REALTIME_VOICE` or `--voice` picks another.

### The inner mind

Use `live --mind chatgpt --no-house-scan` to let the pet look around while keeping its panorama photos read-only.

```bash
uv run opticnerve chatgpt login            # once, to use your ChatGPT plan
uv run opticnerve live --mind chatgpt      # or --mind ollama (OPTICNERVE_OLLAMA_URL, a vision model)
```

Without `--mind`, the pet reacts to what it senses and talks when spoken to. With it, it
also has a life of its own. Every 90 seconds (4 minutes during quiet hours, sooner after
something happens) the mind gets the real time, the quiet hours, where the head points,
the light (color, or the camera's gray night vision), whether someone is around, its own
recent actions, its house map and diary, and one camera frame. It answers with what it
sees and at most one action: look somewhere, a gesture, an emotion, a sound, rarely a few
words, or a conversation it opens itself (it turns to look for the person first and speaks
first; in the morning it tells the night). `live --mind chatgpt --greet` starts by looking
for someone and talking to them.

- The bridge checks every decision instead of trusting it: only known gestures, emotions
  and sounds, positions within the head's range, no sound or voice in quiet hours or with
  nobody around, rare proactive speech. Actions run through pet mode at low priority, so
  its motion budget still applies and anything it senses comes first.
- It keeps watch instead of sleeping, even when the house is empty and it gets bored: at
  night silent, slow looks, a diary note when the light changes (for example when dawn
  turns night vision back to color). The first time someone is around after quiet hours,
  it may tell them about the night in one sentence: the light, its notes and when someone
  was in view, from the start of quiet hours on.
- It looks where things happen: the map keeps how worth watching each spot is (a door or a
  sofa a lot, a bare wall nothing). Full mapping also visits the ceiling and floor.
- It maps the house: `house scan`, or the mind's own `scan`, turns the head around the room
  in one go (outside the motion budget), keeps one sharp full-resolution frame per stop and
  has your ChatGPT plan (`gpt-6.2-sol`) name the things in them: doors, windows, the sofa,
  the table... The camera's lens and head were measured, and every scan works out from the
  frames themselves where each one really looked, so each thing becomes a direction and
  a head position: the pet turns to "the sofa" by name, in its mind and in conversations.
  The frames are also stitched into a panorama; unseen areas stay blank and close or moving
  objects can leave visible seams. The default quick scan keeps the usual 16 views.
  `house scan --coverage full` covers all usable pan/tilt angles (28 views on C210, 36 on
  Pocket 3). The last full reference survives later quick scans. When idle, especially at
  night, the mind can choose full coverage if that lighting has no full reference yet. It
  keeps watch over the whole house, so people in view stay in the scan: the diary notes that
  someone was there (never who), and the stops they hid are looked at again later until they
  are clear (or until the next scan). A scan is kept for the light it was made in, by day or with the camera's night
  vision; at night, or after a noise, `check` visits its important places, compares them
  with the scan of the same light and shows the brain the before and after of whatever
  changed most (a chair that fell, a door left open).
- With vision enabled, `live` compares local room landmarks with its map at startup.
  `house locate` runs the same check without moving or uploading images. A strong
  orientation mismatch withholds old directions until remapping; weak or conflicting
  matches stay unknown. This recognizes a view, not a precise 3D position.
- It hears how loud the house is: the background noise and the loudest moment of the last
  minute, ten minutes and hour, and how far a noise stood out.
- What it learns lives in plain files in the bridge home: `house/map.json` (what it saw at
  each head position), `house/diary.jsonl` and `house/panorama/` (the scan frames, a
  composed picture with the names, and the places). `house show` prints them, `house clear
  --yes` erases them, and you can also edit the map and the diary by hand.
- Brains: `chatgpt` uses `gpt-6-luna` by default (about 3 to 5 seconds per decision,
  careful and honest; it uses your plan's usage, not an API key; `--mind-fast` asks for the
  plan's Fast mode, which uses it 2.5 times faster). `ollama` runs on your
  own GPU: `qwen3.6:35b-a3b` decides in about 2 seconds but invents more. `openai` talks
  to any OpenAI-compatible server (LM Studio, llama.cpp, vLLM...). More in
  [docs/brains.md](brains.md#the-inner-mind).

### Silent watch: `live --mute`

```bash
uv run opticnerve live --mute --mind chatgpt
```

The same pet and inner mind, without a sound and without conversations, so it needs no
realtime key and costs nothing per minute (with `--mind chatgpt`, only your plan's usage).
The camera speaker is never opened; the pet's sounds and the mind's words are left out, and
an emotion is only its gesture. It moves its head, keeps its house map and diary, and hears
the house as usual. A voice for the pet (someone faces the camera while talking, or says its
name with a local STT; `--open-on voice`: any voice) gets an answer of the head: called by
its name, it first looks around for whoever called; it nods, keeps their face in the middle
of the picture while they talk, with a small gesture now and then, and after
`--idle-timeout` seconds of silence goes back to its own life. It answers in quiet hours too
(a head makes no sound), and the mind hears that someone called. Conversation options
(`--provider`, `--greet`...) are refused with `--mute`.

## Pet mode

```bash
uv run opticnerve pet --dry-run      # rehearse: prints what it would do
uv run opticnerve pet
uv run opticnerve behavior-list
```

A small rule engine reads cheap local senses (motion, faces, sound level, darkness,
a covered lens, time of day), keeps a simple mood (energy, boredom) and picks
behaviors with cooldowns and some randomness, so it never feels like a loop. It
prints what it does as JSON lines. If you enrolled as its owner
(`people add NAME --role owner`), it greets you by name.

- **Quiet hours** (`OPTICNERVE_QUIET_HOURS=23:00-08:00`): no sounds, no idle wiggles, and it
  goes to sleep. Add `--privacy-sleep` to also switch the camera to privacy mode
  while it sleeps in those hours; it then wakes up when quiet hours end or when you
  run `pet-wake`.
- **Move budget** (`OPTICNERVE_PET_MAX_MOVES_PER_HOUR`, default 30) so the motor lasts.
- The `serious` persona keeps only the useful reactions, without idle life.
- Rules live in [behaviors.json](https://github.com/jordicor/opticnerve/blob/main/opticnerve/data/behaviors.json); change or add
  your own as described in [docs/customizing.md](customizing.md).

## Games

```bash
uv run opticnerve game list
uv run opticnerve game red-light --kids
uv run opticnerve game statues --music song.mp3     # or --music-external to use your own speaker
```

*Red light, green light*: the camera turns away, calls "red light!", turns back and
catches anyone who moves. Reach the camera and cover its eyes to win. Everything is
judged on your computer from the camera's video; nothing is recorded unless you add
`--save-replay`. Stand where the camera can see you head to toe, 2 to 6 meters away.
If you are caught, step out of the camera's view: players are anonymous, so while more
people are in view than players still in the game, the pet does not judge that round.

*Statues*: dance while the music plays and freeze when it stops; whoever moves is out.
Live games, pet mode, live mode, realtime chat and a speaking Aurvek daemon take turns
using the camera. Stop the active one before starting another. Press Ctrl-C to end a game. If
the head is turned away, it first turns back to the players.

## Brains

| Brain | Command | Needs |
|---|---|---|
| MCP agents (Claude Code, Codex, Claude Desktop...) | `mcp` | the agent |
| Sign in with ChatGPT | `converse --provider chatgpt` | your eligible personal ChatGPT plan and the `chatgpt` extra |
| Local model | `converse` | [Ollama](https://ollama.com) with a model that has tools (and vision, to look) |
| The pet that talks back | `live` | a Gemini, OpenAI or xAI API key and the `realtime` extra |
| Realtime voice chat, one conversation | `realtime` | the same as `live` |
| External brain | `aurvek-converse`, `aurvek-daemon` | an [Aurvek](https://github.com/jordicor/Aurvek) server |

Use your own ChatGPT plan directly from the bridge:

```bash
uv sync --inexact --extra chatgpt
uv run opticnerve chatgpt login
uv run opticnerve converse --provider chatgpt --text "Nod once and say hello"
```

Choose **Continue with ChatGPT** in the browser and authorize plan usage. For a
spoken turn, omit `--text` after configuring speech-to-text. See
[ChatGPT accounts, models, voice and pictures](brains.md#sign-in-with-chatgpt).

Realtime voice (`live` and `realtime`) is experimental. By default it talks in turns
(half duplex), since the camera's speaker and microphone sit a few centimeters apart,
and you can interrupt it by speaking up. Nothing is sent to the provider until someone speaks (`--gate voice`, the
default), and sessions have time limits so a forgotten one cannot run up a bill
(`OPTICNERVE_REALTIME_MAX_MINUTES`, `OPTICNERVE_REALTIME_DAILY_MINUTES`). Try it on your laptop's
speaker and microphone first with `realtime --local-audio`, and run `probe-echo` once
with the camera so it knows how loud its own echo is.

For Gemini (16 kHz) and OpenAI GPT-Live (`openai-live`, 8/16/24 kHz resampled around the 16 kHz
AEC3 + NVIDIA denoiser chain) on Windows with an NVIDIA RTX GPU, optional microphone processing uses
WebRTC AEC3 to reduce speaker echo and NVIDIA to suppress background noise.
Local speech detection opens conversations and, on turn-based Gemini models and GPT-Live, can
interrupt playback without waiting for transcription (`--no-barge-in` mutes GPT-Live while speaking):

```bash
uv sync --inexact --extra realtime --extra audio-processing
# Requires the NVIDIA Audio Effects SDK and its denoiser_16k model already installed.
opticnerve audio-processing aec-nvidia
opticnerve live --provider gemini
# Or with OpenAI GPT-Live 1.2 (add --extra webrtc for --transport webrtc):
opticnerve live --provider openai-live --transport webrtc --proactive-vision
```

`audio-processing` without a mode shows the setting; `audio-processing off` disables
it. The setting belongs to the selected camera (`--camera NAME` for a named profile)
and applies to both `live` and `realtime`. `--audio-processing off|aec-nvidia` overrides
it for one run. AEC uses the actual outgoing audio, including volume changes and
mixed sounds; it needs no chirp calibration. Missing dependencies or an unsupported
provider fail explicitly. The SDK path can be set with `NVIDIA_AFX_SDK`; otherwise
the standard Windows installation directory is used. Processing stays local, and
Gemini Live turn-based models receive speech with a one-second preroll. The setting
does not start a background service or enable recording. Physical C210 acoustics with
GPT-Live + `aec-nvidia`, other devices, and CPU-only filters have not been validated yet.

Gemini Live Duplex 1 uses the same local opening checks. During a conversation
it receives continuous microphone audio, including while it speaks, and decides when
to yield. Both commands reject `--no-barge-in` with this model. With audio processing
off, use headphones or other acoustic isolation to keep speaker audio out of the
microphone. The half-duplex gate used by other models cannot cancel echo.

Details: [docs/brains.md](brains.md). Listening, speech-to-text and wake words:
[docs/hearing.md](hearing.md).

## Memory

```bash
uv run opticnerve memory add --about Alex "Alex's favorite color is green"
uv run opticnerve memory add --about place "The boiler is in the garage"
uv run opticnerve memory show
uv run opticnerve memory search color
uv run opticnerve memory forget alex-1
uv run opticnerve memory sleep --mind chatgpt   # what 'live' does every night
uv run opticnerve memory clear --yes
```

The pet's memory is text in SQLite files of your bridge home, one per scope: each enrolled
person (`people/<id>/memory.db`, it goes where they go), each place (`places/<place>/memory.db`,
with the conversations said there) and the pet itself (`pet/memory.db`). Every fact keeps who
said it, where and when, and whether someone asked to keep it or the pet learned it. A fact
someone forgets leaves only a tombstone (a hash, no text), so it is not learned again. Never
images or audio.

## Where your settings live

Your configuration, passwords, profiles and captures live in the **bridge home**, a
per-user folder outside the repository (`opticnerve doctor` prints it):
`%LOCALAPPDATA%\opticnerve` on Windows and `~/.config/opticnerve` on macOS and
Linux. Use `--home PATH` or `OPTICNERVE_HOME` for another one. Several cameras:
describe them in `cameras.json` there (see
[cameras.example.json](https://github.com/jordicor/opticnerve/blob/main/cameras.example.json)) and pick one with `--camera NAME`. They can
run at the same time: a single `go2rtc start` serves them all (restart it after adding a
camera), and `live --place NAME` runs every camera of a place in one process. A voice that
several of them hear is answered by the one that hears it best (its voice over its own noise
floor; someone looking at a camera counts more), the others leave it to it, and a conversation
follows its person from camera to camera (the same enrolled person recognized at the next one, the
voice heard far better there, or, with nobody recognized, the pet's name said there): the first one
ends without a goodbye and the next one carries on with what was said. A conversation with the owner
(recognized when it began) can see every camera of the place at once (`look_everywhere`, one
picture like the screens of a security desk) and the cameras of the owner's other places
(`look_at_place`: "is anyone at the office?", only while it sees the owner, and it can turn that
camera first, unless a `live` there is using its head); never while someone the pet does not know is
in view, and without the cameras where images were turned off (a `live` tells the other places of the
same bridge home). `"reachable": false` in a profile (`OPTICNERVE_REACHABLE=false`
for every camera) keeps a camera from being looked at or turned from another place. A face can be a
photo or a video, so these two can also ask for a spoken PIN: `pin set` (typed hidden twice; only a
salted hash is kept, in the secret store as `OPTICNERVE_OWNER_PIN`) makes the pet ask the owner to say it,
once per conversation, before either; it checks only digits it has just heard the owner say, one try each
time, and a running `live` follows `pin set` and `pin clear` at once. Instead of saying it, the owner may
type it on a keypad the pet opens on the computer that runs the bridge (buttons for the mouse, a field for
the keyboard): the model and the voice provider never see a PIN typed there. `pin pad` opens that keypad to
try the PIN. Whoever is in the room hears a PIN said aloud, and so does the voice provider;
nothing else keeps it (the lines that said a PIN, right or wrong, are left out of the place's memory,
the log and a conversation that moves to another camera). Three wrong tries in a row pause it for 15
minutes; six lock it until `pin unlock`. `pin status` shows its state, `pin clear --yes` removes it.

Duplex checks a spoken PIN against a fresh local transcription. Without local speech
recognition, use the keypad where available. Captions can arrive late or in pieces.
If the bridge cannot identify every part of a spoken answer, it may omit later lines
with numbers or words such as “one,” “un” or “una” from logs, memory and camera
handoffs for the rest of that conversation.

Each camera keeps its own
house (map, diary, panorama), in `cameras/NAME/`; its `room` (default: the profile name) is how
the place's other cameras name it; its `place` (default: the profile name) keeps the
conversations and what the pet knows there, and its
`model` (C210 or C200, `OPTICNERVE_CAMERA_MODEL` for the camera of `.env`) picks the measured
lens and head its panorama is made with. Its `timezone` (an IANA name such as `Europe/Madrid`;
`OPTICNERVE_TIMEZONE` for the camera of `.env`) is the clock of its place: quiet hours, the diary and
conversation times follow it, stored with their UTC offset so they stay right across a change of
daylight saving time. A camera reached through a router's port forward sets
the outside `rtsp_port` and `onvif_port` in its profile. Every setting is documented in
[.env.example](https://github.com/jordicor/opticnerve/blob/main/.env.example).

Passwords and API keys go to one of two stores (`OPTICNERVE_SECRET_STORE`):

- `file`: the `.env` in the bridge home, as plain text only you can read. The default.
- `keyring`: your computer's own password store, tied to your user (Windows Credential
  Manager, macOS Keychain, a Linux desktop keyring; extra `keyring`). Camera/provider
  secrets stay out of `.env`, but runtime credentials such as `runtime/companion.token`
  can remain in the home. Protect that directory and its backups.

```bash
uv run opticnerve secrets show               # where each secret is kept, never its value
uv run opticnerve secrets set OPENAI_API_KEY # typed hidden (or --file PATH)
uv run opticnerve secrets move --to keyring  # move them all, and out of the other store
```

## Develop without a camera

Most commands accept recorded media and a dry run, so you can work on a train:

```bash
uv run opticnerve pet --dry-run --video-source loop-file:clip.mp4 --audio-source loop-file:room.wav
uv run opticnerve game red-light --dry-run --video-source loop-file:players.mp4
uv run opticnerve gesture giggle --dry-run
```

See [CONTRIBUTING.md](../CONTRIBUTING.md) for tests and style.

## Privacy and safety

- This is a pet, not a security camera. It keeps the house (notice the light, a loud
  noise, the dawn) and keeps its people company. It finds faces on this computer and knows
  only the people who enrolled themselves (`people add`): their templates stay here, and a
  face that matches nobody is compared and dropped. During a conversation its head keeps a
  face in view, and its diary notes only that someone was in view (when, where, how many).
- With the inner mind on, camera frames go to the brain you chose (your ChatGPT account, or
  your own Ollama): one every few minutes, a few more when it looks for someone or checks a
  place; they are not stored. A house scan (`house scan`, or `live --mind chatgpt` on its
  own unless `--no-house-scan`) sends its frames to ChatGPT to name the places and keeps
  them and the panorama on this computer, with whoever was in view. The map and diary hold
  facts about the house only.
- Keep the camera, go2rtc, the STT server and Ollama on your local network or VPN.
  Never forward their ports to the internet. go2rtc listens only on this computer by
  default, and its API asks for a password the bridge makes up and only answers what
  the bridge and its web viewer use.
- `privacy on` stops the camera's video and audio until `privacy off`.
- Tell people in the room when an AI can see or hear through the camera.
- Report security issues privately: [SECURITY.md](../SECURITY.md).

## Troubleshooting

| Problem | Try |
|---|---|
| Anything | `uv run opticnerve doctor --live` prints the fix for each failed check |
| RTSP will not connect | Tapo allows only two of: cloud recording, microSD recording, RTSP/ONVIF. Check that first |
| No sound from the camera | `go2rtc status`, then the TP-Link password; for `401 Unauthorized` try `OPTICNERVE_GO2RTC_TAPO_AUTH=sha256` |
| Gestures do nothing | `ptz-status`; some firmware updates changed ONVIF pan/tilt behavior |
| "ffmpeg on PATH is a Chocolatey shim" (Windows) | the shim would leave ffmpeg running, holding the camera stream: put the real `ffmpeg.exe` folder (inside `C:\ProgramData\chocolatey\lib\ffmpeg`) first on PATH, or install it with `winget install --id Gyan.FFmpeg -e` |
| `privacy` / `led` fail | install the `native` extra, wait a few minutes after a failed login (lockout), and see the hardware guide |
| Full error details | add `--debug` before the command |

## Related projects

People are giving AIs bodies in lovely ways. If you like this, look at:

- [embodied-claude](https://github.com/lifemate-ai/embodied-claude) and
  [familiar-ai](https://github.com/lifemate-ai/familiar-ai): Claude with eyes, neck
  and voice through Tapo cameras and MCP.
- [Reachy Mini](https://huggingface.co/blog/reachy-mini) and Microduck by Pollen
  Robotics: open-source desk robots full of character.
- [lampOS](https://github.com/autonomous-ai/lampOS): an expressive AI lamp.

opticnerve's own focus is personality without an AI model in the loop, games,
creature sounds that need no API key, and Spanish as a first-class language.

## License

[MIT](../LICENSE). Made for fun by Jordi Cor.

**Model licenses.** `models fetch` downloads two face models from their official sources;
they are not part of this repository and keep their own licenses:

- YuNet (face detection, OpenCV Zoo): MIT.
- ArcFace `w600k_r50` from InsightFace's `buffalo_l` (who an enrolled face is): **non-commercial
  research use only** ([InsightFace license](https://github.com/deepinsight/insightface#license)).
  This project is free and non-commercial, and uses it for that. If you use the bridge in
  anything commercial, replace the recognizer (`face-arcface` in `opticnerve/models.py`)
  with one whose license allows it.
