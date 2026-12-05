# Hardware guide

## Compatibility

| Camera | Video | Pan/tilt | Speaker | Privacy / LED | Status |
|---|---|---|---|---|---|
| TP-Link Tapo C210 | yes | yes (ONVIF) | yes (go2rtc `tapo://`) | yes (pytapo, optional) | **tested** |
| TP-Link Tapo C200 | yes | yes (ONVIF; it gives its range in degrees, read from the camera) | expected | expected | **tested**: video, head, panorama, face geometry |
| Tapo C220, C225 (indoor pan/tilt) | expected | expected | expected | expected | untested, reports welcome |
| Tapo C510W, C520WS (outdoor pan/tilt with spotlights) | expected | expected | expected | expected | untested; spotlights not supported yet |
| Fixed Tapo cameras (C100, C110, C120, C320WS, C325WB...) | expected | no (gestures are skipped) | expected | expected | untested |
| Other ONVIF pan/tilt cameras | likely | likely | only with a go2rtc two-way audio source (e.g. ONVIF backchannel, Dahua, Hikvision ISAPI) | no | untested |
| Battery cameras without RTSP (e.g. Tapo C425) | no | no | no | no | not supported |

Please share what works on your camera: see `CONTRIBUTING.md`.

The panorama and following faces use a measured model of the camera's lens and head
(`opticnerve/mind/camera_model.py`): a C210 and a C200 are measured (a C200's head turns the
other way round: its +pan looks right). Set `OPTICNERVE_CAMERA_MODEL` (or `model` in a `cameras.json`
profile) to your camera's; for another model pick the nearest one, and share how it does.

## Tapo app checklist

1. **Camera Account** (required): camera → Settings → Advanced Settings →
   Camera Account. This user/password is what RTSP and ONVIF use. It is not your
   TP-Link account.
2. **Fixed IP** (recommended): reserve the camera's IP in your router (DHCP reservation).
3. **Storage limit**: Tapo cameras allow only two of these three at once: Tapo Care
   cloud recording, microSD recording, and NVR/ONVIF/RTSP access. If RTSP refuses to
   connect, check this first.
4. **Third-Party Compatibility** (only if native features fail): Me → Third-Party
   Services → Third-Party Compatibility. TP-Link warns that enabling it may reduce
   security on some firmware, so only turn it on if `privacy`/`led` or native
   detection do not work without it.

## Speaker (two-way audio)

Tapo cameras only accept audio through their own protocol, which go2rtc speaks
(`tapo://`). It is protected by your **TP-Link account password** (`OPTICNERVE_CLOUD_PASSWORD`),
used only locally. Audio is PCMA at 8 kHz, so it sounds like a phone call: the
bridge's sounds are designed for that band.

If go2rtc logs `401 Unauthorized`, try another hash variant with
`OPTICNERVE_GO2RTC_TAPO_AUTH=sha256` (or `md5`, `account`, `raw`) and restart:
`opticnerve go2rtc stop && opticnerve go2rtc start`.
Use `plain` for passwords with spaces, Unicode or URL delimiters. It encodes them
before passing the camera source to go2rtc.

## Native features (optional, `uv sync --inexact --extra native`)

`privacy on|off` and `led on|off` use the unofficial
[pytapo](https://github.com/JurajNyiri/pytapo) library. Recent firmware usually
needs the user `admin` with your TP-Link account password (`OPTICNERVE_NATIVE_AUTH=admin-cloud`,
the default). The bridge tries **one** login per command: failed logins count towards
a temporary lockout on new firmware, so wait a few minutes after an error.

Privacy mode stops the camera's video **and audio**. Some models also hide the lens
physically; on others it is software only. While the pet "sleeps" in privacy mode
it cannot see or hear, so only a timer or an explicit command can wake it.

## Firmware notes

- Firmware updates have occasionally changed ONVIF pan/tilt behavior on some Tapo
  models (and later fixed it). If `gesture yes` stops working after an update, run
  `opticnerve doctor --live` and report the firmware version.
- Movements are open-loop (velocity × time) and every move ends with an explicit
  Stop, even on errors or Ctrl-C. Expressive gestures return to where they started;
  calibrate `look-behind` for your camera by copying `gestures.json` into your
  bridge home and editing it.

## Tuning on site

- `opticnerve probe-latency` measures snapshot, first-frame, pan/tilt and speaker
  start latencies.
- `opticnerve probe-echo` plays a chirp and records it with the camera
  microphone to measure the speaker-to-mic delay and echo level, which realtime
  conversations use to avoid hearing themselves.

## Lights and music

Camera spotlights are too slow for beat-synced effects. For music-reactive lights,
[WLED](https://kno.wled.ge/) (ESP32 + LED strip, UDP realtime protocol) or Philips Hue
Entertainment are the right tools; support is on the roadmap.
