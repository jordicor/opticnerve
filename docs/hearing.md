# Hearing: inputs, speech-to-text and wake words

How the pet listens: where audio and video come from, how speech becomes text, the
always-on rolling transcript, wake words, and the optional local speech-to-text
server for sharing a CPU or NVIDIA GPU on your network.

All settings below live in your bridge home `.env` (`uv run opticnerve doctor`
prints where it is). Every variable is listed in [.env.example](https://github.com/jordicor/opticnerve/blob/main/.env.example).

> **Be a good roommate.** Tell the people in the room before the pet listens or
> looks. This is a pet, not a monitoring tool.

## Input sources

Every command that captures audio or video defaults to the camera. You can point it
at other inputs instead, which is handy for developing without standing in front of
the camera:

| Source | Audio | Video | Meaning |
|---|---|---|---|
| `camera` | yes | yes | The camera's RTSP stream (default) |
| `mic:<device>` | yes | no | A microphone on this computer (see below) |
| `file:<path>` | yes | yes | A local audio or video file, played once |
| `loop-file:<path>` | yes | yes | A local file played in a loop, for long replays |
| `url:<url>` | yes | yes | Any stream or file ffmpeg can open (RTSP, HTTP...) |
| `profile:<name>` | yes | yes | A named source from `sources.json` in the bridge home |

Pass them with `--audio-source` and `--video-source`, or set the defaults with
`OPTICNERVE_AUDIO_SOURCE` and `OPTICNERVE_VIDEO_SOURCE`.

```bash
uv run opticnerve listen --audio-source loop-file:voice-sample.wav --seconds 20
uv run opticnerve listen --audio-source url:https://example.com/radio.mp3 --seconds 10
uv run opticnerve snapshot --video-source file:clip.mp4
uv run opticnerve look --video-source loop-file:clip.mp4
uv run opticnerve record --video-source url:rtsp://USER:PASS@192.168.1.60:554/stream1 --seconds 10
uv run opticnerve detect --video-source file:clip.mp4 --mode motion
```

**Where relative paths point.** A path typed on the command line is relative to
your current directory. A path written in `.env` or `sources.json` is relative to
the bridge home.

**Camera streams.** With the `camera` source, `--stream` picks the RTSP stream
(`stream1` is full resolution, `stream2` is the light one). The default comes from
`OPTICNERVE_RTSP_STREAM`.

**Microphone level.** Voice detection (pet mode, `live`, `realtime`) needs normal speech
to reach a minimum level. If a camera microphone set low in the Tapo app keeps it from
noticing you, raise `OPTICNERVE_MIC_GAIN_DB` (for example `12`); it applies to every source the
bridge listens to, recordings included.

### Local microphones

```bash
uv run opticnerve mic-list
```

| OS | Use | Notes |
|---|---|---|
| Windows | `mic:<index>` or `mic:<exact name>` | `mic-list` prints the DirectShow devices. There is no `mic:default` on Windows |
| macOS | `mic:default` or `mic:<index>` | List devices with `ffmpeg -f avfoundation -list_devices true -i ""` |
| Linux | `mic:default` or `mic:<source name>` | PulseAudio; list sources with `pactl list short sources` |

### Source profiles

Give reusable inputs a name: copy [sources.example.json](https://github.com/jordicor/opticnerve/blob/main/sources.example.json)
to `sources.json` in your bridge home and edit it.

```json
{
  "laptop-mic":   { "media": "audio", "source": "mic:default", "description": "On Windows use mic:<index>" },
  "room-replay":  { "media": "video", "source": "loop-file:captures/room.mp4" },
  "voice-replay": { "media": "audio", "source": "loop-file:captures/voice-sample.wav" }
}
```

- `media` is `audio`, `video` or `any` (the default). Using an audio profile as a
  video source is an error.
- Keys that start with `_` are ignored, so you can leave notes in the file.
- Relative paths inside `sources.json` resolve inside the bridge home.

```bash
uv run opticnerve source-list
uv run opticnerve listen --audio-source profile:voice-replay --seconds 5
uv run opticnerve detect --video-source profile:room-replay --mode motion
```

Credentials inside `url:` sources are masked in every JSON output.

## Recording and transcribing

| Command | What it does |
|---|---|
| `listen` | Records an audio source to a 16 kHz mono WAV and prints its path |
| `hear` | Records an audio source and, with `--transcribe`, transcribes it in the same step |
| `transcribe FILE` | Transcribes an existing audio or video file |
| `stt-check` | Checks that the speech-to-text backend is configured and reachable |
| `vad-check FILE` | Runs the local silence detector over a WAV file |

```bash
uv run opticnerve listen --seconds 10
uv run opticnerve hear --seconds 5 --transcribe --stt-language en
uv run opticnerve hear --audio-source mic:0 --seconds 5 --transcribe --backend deepgram
uv run opticnerve transcribe captures/voice-sample.wav --backend openai --stt-language en
uv run opticnerve transcribe captures/clip.mp4 --backend elevenlabs --diarize
```

Recordings and transcripts go to `captures/` in the bridge home (`OPTICNERVE_OUTPUT_DIR`)
unless you pass `--out`. `transcribe` writes a JSON file and a `.txt` next to it.

Shared flags of `hear`, `transcribe` and `stt-check`:

| Flag | Meaning |
|---|---|
| `--backend` | `local-whisper`, `local-http`, `elevenlabs`, `openai` or `deepgram`. Defaults to `OPTICNERVE_STT_BACKEND`, then `local-http` |
| `--stt-url` | Only for `local-http`. Defaults to `OPTICNERVE_STT_URL` |
| `--stt-language` | ISO language code such as `en` or `es`. Leave it out to let the backend detect it. The global `--language` (before the command) is the persona language, not this one |
| `--diarize` | `transcribe` only, ElevenLabs only: label who is speaking |
| `--no-audio-events` | `transcribe` only, ElevenLabs only: skip tags for laughter, applause and similar |
| `--out` | `transcribe` only: where to write the transcript JSON |

`hear` also takes `--seconds` (default 10), `--audio-source` and `--stream`.

### Checking the backend

```bash
uv run opticnerve stt-check
uv run opticnerve stt-check --backend deepgram --audio captures/voice-sample.wav --stt-language en
```

For `local-http`, `stt-check` calls the server's `/health` endpoint and reports
`health_ok`. For cloud backends it checks that the API key is set. With `--audio`
it also prints the `text` and the `transcription_backend` that produced it. `doctor` includes the same
configuration check, and `doctor --live` also asks a `local-http` server for its health.

## Speech-to-text backends

Run `opticnerve setup --hearing` for hearing alone, including on a computer without
a camera. **On this computer** installs the optional speech software in the bridge's
Python environment. Setup checks CUDA support and free memory. It suggests multilingual
`large-v3-turbo` on a working FP16 GPU with at least 4 GiB free, or an INT8 CPU
model based on available system memory (`small` from 3 GiB, `base` from 1.5 GiB,
`tiny` below that). A CPU that needs FP32 gets `small` from 4 GiB. These are starting points for short voice commands. You can
change the device and model before accepting the download.

Setup plays no sound. It feeds a bundled English or Spanish voice clip directly to
the selected recognizer and saves the settings once it recognizes the direction in
the clip. The two WAVs were synthesized offline with eSpeak NG. For another server
or a cloud provider, the default check sends no audio. Alternatively, you can send
the bundled clip to test transcription. This can use cloud API credits and also works
with transcription-only credentials or servers that omit `/health`. To deliberately install,
download, test and save the local recommendation from a script, use
`opticnerve setup --hearing --non-interactive`.

| Backend | Needs | Model setting (default) | Runs |
|---|---|---|---|
| `local-whisper` | `local-stt` extra and a downloaded model | `OPTICNERVE_WHISPER_MODEL`, `OPTICNERVE_WHISPER_DEVICE`, `OPTICNERVE_WHISPER_COMPUTE_TYPE` | in the bridge process |
| `local-http` | `OPTICNERVE_STT_URL` | `OPTICNERVE_STT_HTTP_MODEL` (`whisper-1`), or the model loaded by the bundled server | on your network |
| `elevenlabs` | `ELEVENLABS_API_KEY` | `ELEVENLABS_STT_MODEL_ID` (`scribe_v2`) | cloud |
| `openai` | `OPENAI_API_KEY` | `OPENAI_STT_MODEL` (`whisper-1`) | cloud |
| `deepgram` | `DEEPGRAM_API_KEY` | `DEEPGRAM_STT_MODEL` (`nova-2`) | cloud |

```bash
# .env in the bridge home
OPTICNERVE_STT_BACKEND=deepgram
DEEPGRAM_API_KEY=...
```

`local-http` talks to any OpenAI-compatible `/v1/audio/transcriptions` endpoint
(multipart upload with a `file` field, JSON answer with `text`). The bundled
[`stt-server`](#local-stt-server) speaks exactly that, and so do servers such as
[speaches](https://github.com/speaches-ai/speaches).

Cloud backends send every clip to the provider and use API credits. Keep that in
mind with the always-on loop below.

**Fallback.** `OPTICNERVE_STT_FALLBACK_ENABLED=true` makes a failed transcription retry
with every other configured backend, in the order `local-http`, `elevenlabs`,
`openai`, `deepgram`, `local-whisper`. It is off by default, because a silent switch to a cloud
backend can spend credits without you noticing. (`transcribe --backend elevenlabs`
always uses ElevenLabs directly.)

## Rolling transcript and `listen-daemon`

`listen-daemon` gives the pet a short "auditory memory": it listens in a loop and
keeps the last few minutes of what was said in `runtime/transcript.jsonl` in the
bridge home. Each segment goes through:

```text
audio source -> local VAD -> wake word (optional) -> speech-to-text -> rolling transcript
```

```bash
uv run opticnerve listen-daemon --dry-run                 # print the resolved setup and exit
uv run opticnerve listen-daemon --stt-language en
uv run opticnerve listen-daemon --backend local-http \
  --stt-url http://GPU_PC_IP:8000/v1/audio/transcriptions --segment-seconds 8 --window-minutes 10
uv run opticnerve listen-daemon --audio-source mic:0 --backend openai --stt-language en
uv run opticnerve listen-daemon --audio-source loop-file:voice-sample.wav --stt-language en
uv run opticnerve listen-daemon --wake-engine openwakeword --wake-model models/hey-mochi.onnx
```

| Flag | Default | Meaning |
|---|---|---|
| `--segment-seconds` | `8` | Length of each recorded segment |
| `--window-minutes` | `10` | How much transcript to keep; older lines are dropped |
| `--backend`, `--stt-url`, `--stt-language` | from `.env` | Speech-to-text, as above |
| `--audio-source`, `--stream` | from `.env` | What to listen to |
| `--no-vad` | VAD on | Transcribe every segment, even silent ones |
| `--vad-threshold` | `0.012` | Loudness (RMS, 0 to 1) that counts as sound in a 30 ms frame |
| `--vad-min-voiced-ratio` | `0.05` | Share of loud frames a segment needs to be transcribed |
| `--wake-engine` and friends | `OPTICNERVE_WAKE_*` | Optional wake word, see below |
| `--dry-run` | | Print the resolved configuration and exit, without camera or STT server |

Progress goes to stderr: transcribed lines, skipped silent segments and wake-word
scores. Stop it with Ctrl+C. Segments are recorded one after another, so there is
a short gap between them; a word that falls on the boundary can be lost.

Read the window with `transcript`:

```bash
uv run opticnerve transcript --minutes 5            # [HH:MM:SS] text, one line per entry
uv run opticnerve transcript --minutes 10 --json    # list of {ts, iso, text}
```

`--minutes` defaults to 5. If nothing has been transcribed yet, it prints nothing
and exits with code 0. The file only ever holds the last `--window-minutes` and stays
on your computer; delete it whenever you like.

### Tuning the silence gate

The VAD is a simple local loudness check, so silent segments never reach the STT
backend. Record a few samples in the real room and look at the numbers:

```bash
uv run opticnerve listen --seconds 5 --out room-quiet.wav
uv run opticnerve vad-check room-quiet.wav
uv run opticnerve vad-check room-quiet.wav --threshold 0.02 --min-voiced-ratio 0.1
```

The result has `rms`, `peak`, `voiced_ratio` and `speech_like`. Pick values where
your quiet room is `false` and normal speech is `true`, then pass them to
`listen-daemon` as `--vad-threshold` and `--vad-min-voiced-ratio`. `vad-check` needs
a 16-bit PCM WAV, which is what `listen` writes.

## Kept sounds

`live --keep-sounds` keeps a recording of every loud noise the hearing sense notices (a spike
well above the room's noise floor): four seconds before it and four after, from the audio
the bridge already holds (a 10-second ring), as a WAV in `house/sounds/` of the bridge home
with `heard.jsonl` as its index (when, how long, how loud and how many dB above the quiet
room). Only one clip is made at a time (a noise inside a clip being kept is in it), none
while a conversation is open (conversations are never recorded), and clips older than seven
days go (at most 200).

```bash
uv run opticnerve live --mind chatgpt --keep-sounds
uv run opticnerve heard list                  # id, time, length, dB above the quiet room
uv run opticnerve heard play 20261119-031205  # through the camera speaker
uv run opticnerve heard clear --yes
```

In a conversation the pet knows how many recordings it kept in the last 12 hours, and the
model gets `heard_sounds` (the list) and `play_heard_sound` (plays one after what it is
saying, scaled so a bang does not blast the room): "did anything happen tonight?", "play it".

The hearing sense also keeps the room's sound levels for the inner mind (the background
noise and the loudest moment of the last minute, ten minutes and hour), and a conversation
checks the last seconds the person spoke before each reply for a whisper: few frames with a
pitch (autocorrelation) and a noise-like spectrum (spectral flatness between 300 and 3,400
Hz). A whispered question is answered at about a third of the volume.

## Wake words

A wake word makes the pet answer only when it is called. It is off by default
(`OPTICNERVE_WAKE_ENGINE=off`) and needs the optional `wake` extra on the computer that
listens:

```bash
uv sync --extra wake --extra vision --extra mcp
```

`uv sync` installs exactly the extras you name, so list every extra you already use,
or add just this one with `uv sync --inexact --extra wake`.

The wake word is checked per segment. When it is detected anywhere in a segment, the
whole segment is transcribed, so say the wake word and your request together.

### openWakeWord (recommended)

[openWakeWord](https://github.com/dscripka/openWakeWord) runs fully on your computer.
You need a model for your word, for example `models/hey-mochi.onnx` in the bridge home.

Test a recording first. `wake-check` needs a 16 kHz mono 16-bit WAV, which is what
`listen` records:

```bash
uv run opticnerve listen --seconds 4 --out hey-mochi-test.wav
uv run opticnerve wake-check hey-mochi-test.wav --wake-model models/hey-mochi.onnx
```

The JSON has `detected`, `max_score`, `max_label`, `detection_count` and up to 20
`detections` with the second they happened. Use real audio from the camera to pick
a threshold, then turn it on in `.env`:

```bash
OPTICNERVE_WAKE_ENGINE=openwakeword
OPTICNERVE_WAKE_MODEL_PATH=models/hey-mochi.onnx
OPTICNERVE_WAKE_THRESHOLD=0.55
```

or for one run:

```bash
uv run opticnerve listen-daemon --wake-engine openwakeword \
  --wake-model models/hey-mochi.onnx --wake-threshold 0.55
```

#### Synthetic samples

`wake-samples-build` gives you a first set of samples for testing or for training a
model with openWakeWord's own training tools. It makes a few clips of the phrase
with ElevenLabs text-to-speech (needs `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID`),
then varies them (quieter, louder, slower, faster, room echo) into 16 kHz mono WAVs
with a `manifest.json`.

```bash
uv run opticnerve wake-samples-build --phrase "hey mochi" --dry-run   # show the plan, no API calls
uv run opticnerve wake-samples-build --phrase "hey mochi" --count 24 --tts-count 6
```

| Flag | Default | Meaning |
|---|---|---|
| `--phrase` | required | The wake word or phrase, for example the pet's name |
| `--count` | `24` | Number of final WAV samples |
| `--tts-count` | `6` | Number of ElevenLabs clips to generate (reused on later runs) |
| `--voice` | `default` | Voice alias (`default`, `excited`) or a 20-character ElevenLabs voice id |
| `--out-dir` | `datasets/wake/<phrase>` in the bridge home | Output folder |
| `--dry-run` | | Print the plan without calling ElevenLabs |

Synthetic voices are only a start: reliable thresholds need real recordings from the
camera or microphone you will actually use.

### Picovoice Porcupine

[Porcupine](https://picovoice.ai/platform/porcupine/) also processes audio on your
computer, but needs a Picovoice AccessKey and a `.ppn` keyword file made in the
Picovoice Console for a custom word. Keep the key in `.env`
(`PICOVOICE_ACCESS_KEY=...`), not on the command line.

```bash
# Quick install test with a built-in keyword:
uv run opticnerve wake-check test.wav --wake-engine porcupine --porcupine-keyword picovoice

# Your own keyword:
uv run opticnerve wake-check test.wav --wake-engine porcupine --porcupine-keyword-path models/hey-mochi.ppn
uv run opticnerve listen-daemon --wake-engine porcupine \
  --porcupine-keyword-path models/hey-mochi.ppn --porcupine-sensitivity 0.55
```

### Wake-word settings

Flags work on `wake-check`, `listen-daemon` and `aurvek-daemon`; the variables set
the defaults.

| Flag | Variable | Default | Meaning |
|---|---|---|---|
| `--wake-engine` | `OPTICNERVE_WAKE_ENGINE` | `off` | `off`, `openwakeword` or `porcupine` (`wake-check` uses `openwakeword` when this is `off`) |
| `--wake-model` | `OPTICNERVE_WAKE_MODEL_PATH` | | openWakeWord model (`.onnx` or `.tflite` path, or a pre-trained model name) |
| `--wake-threshold` | `OPTICNERVE_WAKE_THRESHOLD` | `0.55` | openWakeWord score (0 to 1) that counts as a detection |
| `--wake-inference-framework` | `OPTICNERVE_WAKE_INFERENCE_FRAMEWORK` | `onnx` | `onnx` or `tflite` |
| `--wake-vad-threshold` | `OPTICNERVE_WAKE_VAD_THRESHOLD` | `0` | openWakeWord's own voice filter (0 to 1); `0` disables it |
| `--wake-speex` / `--no-wake-speex` | `OPTICNERVE_WAKE_SPEEX` | `false` | openWakeWord Speex noise suppression, where openWakeWord supports it (Linux) |
| `--picovoice-access-key` | `PICOVOICE_ACCESS_KEY` | | Porcupine AccessKey |
| `--porcupine-keyword-path` | `OPTICNERVE_PORCUPINE_KEYWORD_PATH` | | Custom `.ppn` keyword file |
| `--porcupine-keyword` | `OPTICNERVE_PORCUPINE_KEYWORD` | | Built-in keyword, for quick tests |
| `--porcupine-model-path` | `OPTICNERVE_PORCUPINE_MODEL_PATH` | | Porcupine language model (`.pv`) for non-English keywords |
| `--porcupine-sensitivity` | `OPTICNERVE_PORCUPINE_SENSITIVITY` | `0.55` | 0 to 1; higher misses less but has more false alarms |

## Local STT server

The bridge ships an optional speech-to-text server:
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) behind an
OpenAI-compatible API. Run it on a computer with a CPU or a supported NVIDIA GPU, either the one that
runs the bridge or another computer on your network. That computer does not need a
camera or a `.env`.

```bash
git clone https://github.com/jordicor/opticnerve.git
cd opticnerve
uv sync --inexact --extra stt-server
uv run opticnerve stt-server                    # this computer only (127.0.0.1:8000)
uv run opticnerve stt-server --host 0.0.0.0     # reachable from your LAN
uv run opticnerve stt-server --device cpu --compute-type int8 --model small   # no GPU, slower
```

When it starts, the server prints the exact URL to put in `OPTICNERVE_STT_URL` (with its
LAN address when you use `--host 0.0.0.0`). Then, on the computer that runs the
bridge:

```bash
# .env in the bridge home
OPTICNERVE_STT_BACKEND=local-http
OPTICNERVE_STT_URL=http://GPU_PC_IP:8000/v1/audio/transcriptions
```

```bash
uv run opticnerve stt-check
uv run opticnerve stt-check --audio captures/voice-sample.wav
```

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address. `0.0.0.0` serves your LAN: trusted networks only |
| `--port` | `8000` | Port |
| `--model` | Saved or recommended | faster-whisper model name or local directory |
| `--device` | Saved or recommended | `cuda` or `cpu` |
| `--compute-type` | Saved or device default | `float16` on a GPU, `int8` on a CPU |
| `--beam-size` | `5` | Beam search width; lower is a little faster |
| `--no-vad` | VAD on | Turn off faster-whisper's built-in silence filter |

`large-v3` is the most accurate; `distil-large-v3` or `medium` answer faster if
latency matters more. The server detects the language when the request does not
say. Endpoints: `POST /v1/audio/transcriptions` (field `file`, optional `language`,
`response_format=json|text`, uploads up to 25 MiB) and `GET /health`.

> **Keep it on your network.** The STT server has no authentication. It binds to
> 127.0.0.1 by default; use `--host 0.0.0.0` only on a LAN you trust, allow the port
> only for private networks in your firewall, and never forward it to the internet.

### CUDA notes

- faster-whisper needs the NVIDIA driver plus the CUDA 12 cuBLAS and cuDNN 9
  libraries. PyTorch is not needed.
- The quickest way to get the libraries is the NVIDIA wheels, installed into the
  same environment:

  ```bash
  uv pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
  ```

  They are not part of the `stt-server` extra, and `uv sync` removes packages it
  does not know about, so run this again after each `uv sync`. Installing the CUDA 12
  toolkit and cuDNN 9 system-wide works too.
- On Windows the server finds the wheels' DLLs by itself. On Linux, follow the GPU
  notes in the faster-whisper README.
- If the model cannot load on the GPU, the server stops with hints. It never falls
  back to the CPU silently: use `--device cpu --compute-type int8` for that.
