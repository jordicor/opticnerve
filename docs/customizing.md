# Customizing your pet

Everything that gives the pet its character is plain JSON and Markdown. The packaged
defaults live in `opticnerve/data/`; your own versions go into your **bridge home**
(`uv run opticnerve doctor` prints where it is), so updates never overwrite them.

| What | Packaged file | Your override in the bridge home | Override rule |
|---|---|---|---|
| Persona packs | `data/personas/<name>/` | `personas/<name>/` | a folder with the same name replaces the packaged one entirely |
| Gestures | `data/gestures.json` | `gestures.json` | entries with the same name replace the packaged ones; new names are added |
| Pet behaviors | `data/behaviors.json` | `behaviors.json` | rules and sequences with the same name replace the packaged ones; new names are added |

Every file is validated when it loads, and a mistake stops the command with a message
that names the file, the entry and what is wrong. Check your changes with the read-only
commands: `persona-list`, `emotion-list`, `phrase-list`, `gesture-list`, `behavior-list`.

## Persona packs

A persona pack is a folder:

```text
personas/
  pirate/
    persona.json        metadata and the emotion table
    prompt.en.md        system prompt for AI brains ({name} becomes the pet's name)
    prompt.es.md
    phrases.en.json     short pre-written lines
    phrases.es.json
```

The easiest way to start is to copy a packaged pack (`kawaii`, `buddy`, `serious` or `guardian`)
into `<bridge home>/personas/` under a new name and edit it. Then try it with
`--persona pirate` before you set `OPTICNERVE_PERSONA=pirate` in your `.env`.

### persona.json

```json
{
  "display_name": "Pirate parrot",
  "description": "A loud, cheerful parrot who has seen the seven seas.",
  "default_name": "Captain",
  "ambient": true,
  "voice": "default",
  "realtime_voices": {"gemini": "Puck"},
  "emotions": {
    "happy": {"gesture": "happy-dance", "sound": "happy", "description": "Delighted."},
    "annoyed": {"gesture": "no", "sound": "grumble", "description": "Not amused."}
  },
  "behaviors": {"disabled": ["sneeze"], "weights": {"idle-chirp": 2}}
}
```

- `default_name`: used when `OPTICNERVE_PET_NAME` is empty. The name also seeds the pet's
  creature voice, so two pets with different names sound different.
- `ambient`: `true` gives the pet idle life (wiggles, chirps, naps) in pet mode;
  `false` keeps only useful reactions, like the `serious` persona.
- `voice`: the ElevenLabs voice alias for `OPTICNERVE_SPEECH=voice` (`default` or `excited`).
- `realtime_voices` (optional): the voice of `live` and `realtime` conversations per provider
  (`gemini`, `openai`, `xai`), used when `OPTICNERVE_REALTIME_VOICE` is empty, so the pet always sounds the same.
- `emotions`: the closed list of feelings that AI brains and pet behaviors may use.
  Each one pairs a gesture (from `gesture-list`) with a sound (from `sound-list`).
  Pet behaviors refer to emotions by name. Lively personas need `happy`, `annoyed`,
  `relieved`, `shy`, `surprised`, `confused` and `sleepy`; calm ones (`"ambient": false`)
  need `attentive` and `agree`. If one is missing, `behavior-list` and `pet` stop with
  a message naming the rule and the emotion. They also check that the emotions behaviors
  use have an existing sound and a gesture that returns home (not `fall-asleep` or `wake-up`).
- `behaviors` (optional): turn off packaged rules for this persona, or make random
  idle rules more (`2`) or less (`0.5`) frequent.

### Prompts and phrases

`prompt.<lang>.md` is the personality for AI brains (`converse`, `realtime`, MCP
instructions). Keep it short: who the pet is, how it talks, and that it should prefer
emotions over long speeches.

`phrases.<lang>.json` maps line names to text. All packs share the same names
(`hello`, `cant-see`, `game-intro`, `red-light`...), because pet mode and games play
them by name. Keep every name of the pack you copied; change only the text. Lines are
spoken as creature babble by default, or with real words when `OPTICNERVE_SPEECH=voice`
(pre-render them with `phrase-build` so they play instantly).

## Gestures

A gesture is a list of pan/tilt steps:

```json
{
  "wiggle": {
    "description": "A tiny happy wiggle.",
    "steps": [
      {"pan": 0.4, "tilt": 0.0, "seconds": 0.2},
      {"pan": -0.4, "tilt": 0.0, "seconds": 0.4, "pause": 0.1},
      {"pan": 0.4, "tilt": 0.0, "seconds": 0.2}
    ]
  }
}
```

- `pan` and `tilt` are speeds from -1 to 1 (pan: left is negative; tilt: up is
  positive). `seconds` is how long the step moves; `pause` holds still afterwards.
- Movement is open loop (speed × time), and every gesture ends with an explicit stop,
  even on errors or Ctrl-C.
- **Return home.** Make the sum of `speed × seconds` zero on each axis, as in the
  example, so the head ends where it started. Pet behaviors only accept gestures that
  return home (plus the `fall-asleep` / `wake-up` pair); `gesture-list` shows a
  `returns_home` flag for each one.
- Each camera model moves a little differently. To retune a packaged gesture, copy
  just that entry into your own `gestures.json`. `look-behind` (a half turn) is the one
  that most often needs calibration.
- Rehearse with `uv run opticnerve gesture wiggle --dry-run`, then try it for real,
  slower at first with `--speed-scale 0.5`.

## Pet behaviors

`behaviors.json` describes what the pet does in pet mode, without any AI model:

```json
{
  "rules": [
    {
      "name": "happy-to-see-you",
      "description": "Someone arrived in the afternoon: a happy wiggle and their name.",
      "on": "person_arrived",
      "priority": 72,
      "cooldown_s": 600,
      "cooldown_group": "greet",
      "when": {"time": "15:00-20:00"},
      "actions": [
        {"express": "happy", "only": "lively"},
        {"say": "{owner}!"},
        {"set_state": "attentive"}
      ]
    }
  ]
}
```

**When a rule fires.** `on` is one sensed event or a list of them:
`lens_blocked`, `lens_clear`, `motion_start`, `motion_stop`, `motion_edge`,
`person_arrived`, `room_empty`, `face_close`, `dark`, `light`, `light_flash`,
`loud_noise`, `voice_activity`, `wake_request`, or `tick` (about once a second, for idle
life and timers). `states` limits the engine states where it may fire (default
`["idle", "attentive"]`; `sleeping` is the third one).

**Guards** in `when` must all hold:

| Key | Example | Meaning |
|---|---|---|
| `min` / `max` | `{"boredom": 0.6}` | mood thresholds: `energy`, `boredom`, `social`, `arousal` (0 to 1) |
| `conditions` | `{"dark": true, "present": false}` | sensed conditions: `lens_blocked`, `dark`, `motion`, `present` |
| `min_duration` | `120` | seconds the state and the listed conditions have held |
| `time` | `"22:00-07:00"` | local time window, may wrap midnight |
| `quiet_hours` | `false` | only inside (`true`) or outside (`false`) `OPTICNERVE_QUIET_HOURS` |
| `match` | `{"side": "left"}` | event data that must match |
| `probability` | `0.02` | chance per evaluation, for rare idle life |

**Kinds.** `kind` is `responsive` (default, every persona), `lively` (only personas
with `"ambient": true`) or `ambient` (idle life: lively personas only, never in quiet
hours).

**Timing.** `cooldown_s` is seconds before the rule may fire again, or `[min, max]`
for a random cooldown. Rules in the same `cooldown_group` share one cooldown.
`priority` (0 to 100) decides which rule wins; a running behavior is interrupted,
between steps, only by a higher priority.

**Steps** in `actions`, one action each:
`{"express": emotion}`, `{"gesture": name}`, `{"sound": name}`, `{"phrase": name}`,
`{"say": text}`, `{"wait": seconds}`, `{"wait_until_not": condition, "timeout": s}`,
`{"sleep": true}`, `{"wake": true}`, `{"set_state": "idle" | "attentive"}`.
Add `"only": "lively"` or `"only": "calm"` to keep a step for personas with or without
idle life (not on `sleep` and `wake` steps: use the rule's `kind` or disable it per
persona instead). In `say`, `{pet}` is the pet's name and `{owner}` the name of the owner
enrolled with `people add NAME --role owner` (the step is skipped while there is none).

**Sequences** (`"sequences": {"hatch": [...]}`) are fixed shows made of `express`,
`gesture`, `sound`, `phrase`, `say` and `wait` steps. They must end with the head home:
a `wake-up` after every `fall-asleep`.

**Built-in limits** you do not need to write yourself: no sounds and no idle life in
quiet hours, a move budget per hour (`OPTICNERVE_PET_MAX_MOVES_PER_HOUR`, of which idle life
may use two thirds), and the senses ignore what they see and hear while the pet itself
moves or speaks.

Test a new rule offline with recorded media:

```bash
uv run opticnerve behavior-list
uv run opticnerve pet --dry-run --duration 60 --video-source loop-file:room.mp4 --audio-source loop-file:room.wav
```

The dry run prints every event, rule and action as JSON lines without moving the
camera or playing a sound. Use clips of at least 5 seconds at 25 fps: very short or
low frame rate clips are delivered in bursts.

## Sounds

The pet's sounds (`sound-list`) are synthesized locally from code in
`opticnerve/sounds.py`, tuned for the camera's telephone-band speaker
(300 to 3400 Hz). They cannot be overridden by a file yet; new sounds are welcome as
pull requests (see [CONTRIBUTING.md](../CONTRIBUTING.md)). `sound-build` pre-renders all
of them in your pet's voice.
