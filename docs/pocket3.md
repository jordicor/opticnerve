# DJI Osmo Pocket 3 body (Windows)

Connect the Pocket by USB, select **Webcam**, place it on a stable support, and disable
its own ActiveTrack so that it does not compete with the bridge. This implementation
uses Windows DirectShow camera controls, not a DJI cloud API. No firmware changes.

Install the optional dependencies without removing existing extras:

```powershell
uv sync --inexact --extra pocket3 --extra vision --extra realtime
```

Add a profile to the existing `cameras.json` in the bridge home, preserving its other
entries. Device names must match the connected devices exactly:

```json
{
  "pocket3": {
    "model": "POCKET3",
    "host": "",
    "user": "",
    "usb_video_device": "OsmoPocket3",
    "video_source": "webcam:OsmoPocket3",
    "audio_source": "mic:Microphone (OsmoPocket3)",
    "mic_gain_db": 0,
    "speaker_camera": "",
    "place": "home",
    "room": "living room",
    "timezone": "America/New_York"
  }
}
```

`speaker_camera: ""` explicitly routes sound to the primary Tapo profile. A named
Tapo profile works too. Its speaker volume and go2rtc stream are used; the Pocket's
microphone gain, camera geometry, sources, and room map remain its own. The bridge
reserves both bodies during live runs. Two simultaneous bodies cannot share one
speaker; use `--camera pocket3`, not a place containing both Pocket and its speaker.

```powershell
opticnerve --camera pocket3 doctor
opticnerve --camera pocket3 ptz-status
opticnerve --camera pocket3 house scan
opticnerve --camera pocket3 house scan --coverage full
opticnerve --camera pocket3 house locate
opticnerve --camera pocket3 --persona guardian live --provider gemini --mind chatgpt
```

The house scan uses the configured ChatGPT plan and sends images to its visual model.
Normal vision, recognition, enrollment, and memory permissions still apply. The
Pocket map is separate from the Tapo map. Run a new scan if the support is moved.

For an existing NVIDIA/AEC installation, enable the same processing for this profile:

```powershell
opticnerve --camera pocket3 audio-processing aec-nvidia
```

The echo reference comes from audio actually sent to the routed Tapo speaker.
The captured microphone is the Pocket's. Neither processing nor its dependencies
are enabled implicitly for other profiles. See the README audio-processing section
for the NVIDIA SDK and Python extra requirements.

## Available behavior

- Live conversations, guardian observations, gestures, face tracking, room mapping,
  and MCP use the existing implementations. A single 1920x1080 USB video feed supplies
  the live sensors, recognition, maps, and tool images.
- Pan uses the advertised -35..215 degree range. Tilt uses a verified -65..90
  degree envelope: USB advertises -90, but downward travel stops around -67..-70
  depending on pan. Normalized tilt is therefore -0.7222..1. Commands are serialized
  per axis because sending both axes together can overwrite a pending USB command.
  The driver checks the reached position. A diagonal gesture divides its duration
  between the two axes.
- `inspect_detail(factor)` is advertised only for a body that supports it. It returns
  a fresh image at 1–4x digital zoom, then restores the previous wide view even when
  capture fails. Sensors ignore the temporary zoom while the tool owns the motion
  lock. Center the subject first; a subject beyond the mechanical limit cannot be
  centered by software. Digital zoom does not recover detail absent from the sensor.
- The guardian can request the same inspection as an `inspect_detail` action. It
  receives the image on its next observation. Conversation tools honor vision-off
  settings and the existing image budget.
- The model is told which body it has and that its voice is on a separate speaker.
- Mapping keeps the existing 16-view quick scan. The optional full scan uses 36
  views across the usable head range; the lens extends coverage past the head's
  center directions. Full references survive later quick scans. Local landmarks
  check orientation at `live` startup when vision is enabled, or with `house locate`.
  A strong mismatch requires remapping; a featureless view reports unknown.

## Limits

The verified capture mode is Windows USB, MJPEG, 1920x1080 at 30 fps input (5 fps to
the shared sensors), at 1x between inspections, without an accessory lens. The
geometry was fitted from nine real views and checked on two other views; room scans
also refine their poses from overlapping image features.

The supported output is a routed Tapo speaker. The Pocket's Windows playback endpoint
has not produced usable speaker audio in the hardware tests. There are no Tapo privacy,
LED, infrared night vision, or ONVIF preset controls on this body. A USB disconnect
raises an error; it does not silently select another camera or microphone. Pan travel
does not cover a full circle, so orient the support toward the part of the room to watch.

DualSense haptics and other bodies are separate future work. Their capabilities should
be added to the body description and tools when implemented, without giving every body
tools it cannot execute.
