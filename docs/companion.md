# Pocket companion

The companion adds a conversational camera operator to the realtime voice
sessions. You can talk freely, discuss a script, ask for framing advice, move the
Pocket in small steps, and, over Wi-Fi, start or stop a video on its microSD card,
select a native ActiveTrack target, or change FT (Selfie). The model calls camera
tools; voice input is not limited to a list of command phrases.

This is an experimental, unofficial Pocket 3 integration. See the validation
boundary below before relying on it for a recording.

## Settings and preview measurements

`camera_settings` reads fresh Pocket Wi-Fi telemetry: color profile (Normal,
HLG or D-Log M), auto/manual exposure, current ISO and shutter, exposure
compensation, white balance, focus mode, video format and orientation. Unknown
firmware values remain unknown. USB does not advertise recording settings.
Color profile and exposure mode are independent choices.

`camera_set_setting` changes one setting on an explicit request and reads it back
before reporting success. It requires normal Video mode with recording stopped
and saving complete. It never switches exposure modes, stops recording, or changes
another setting to make a request work. A timeout is an uncertain result: read the
settings before deciding what to do next. Values persist on the Pocket.

| Setting | Values (strings) | Condition |
| --- | --- | --- |
| `color_profile` | `normal`, `hlg`, `d_log_m` | Video standby |
| `white_balance` | `auto`, or `2000` through `10000` in 100 K steps | Video standby |
| `exposure_mode` | `auto`, `manual` | Video standby |
| `iso` | `auto`, `50`, `100`, `200`, `400`, `800`, `1600`, `3200`, `6400` | Manual exposure |
| `shutter` | Supported reciprocal speeds, such as `1/60`, `1/120`, `1/500` | Manual; no longer than one frame at 24–60 fps |
| `ev_thirds` | `-9` through `9` (one step is 1/3 EV) | Auto exposure |

For example, `{"setting":"white_balance","value":"5600"}` requests 5600 K;
`{"setting":"ev_thirds","value":"-2"}` requests −2/3 EV. The readback separates
`selected_iso` and `selected_shutter` from the current effective ISO and shutter.
Unavailable or unrecognized selections remain null. Format, FPS and focus are
read-only; they are not changed as a side effect of another tool.

With image sharing enabled, `camera_analyze_frame` returns a fresh preview and
local measurements: 64-bin luma/RGB histograms, brightness percentiles,
near-black/near-white pixel fractions, a 3-by-3 brightness grid, and edge scores.
A second analysis within three seconds can quantify frame-to-frame change.
For subject-specific advice, the model can select a region using that result's
`frame_id`. Its brightness, background difference and framing margins are
computed from the same image. One frame stays in RAM for at most ten seconds;
it is cleared when image sharing is disabled, the conversation ends, or a manual
move, scene scan, zoom change or selfie-tracking setting invalidates the view.
Native tracking may move the head while this historical image is retained;
the returned age describes when it was received. Histograms use the full decoded
JPEG without downsampling, so averaging does not hide small bright or dark areas.
No extra vision-provider request is needed to calculate these numbers.

These are compressed-preview measurements, not a sensor histogram or an analysis
of the recorded 10-bit file. Near-white pixels do not prove lost highlights in
the recording, and edge scores do not establish correct focus. The model must
read the actual camera settings before interpreting a flat-looking D-Log M view.
Subject regions are model-selected boxes, not person identification.

Settings, voice authorization, phone views and Pocket coaching require APK and server builds of the same protocol.

### Gemini Live, OpenAI Live and Pocket visual coaching

Before starting a conversation, open **Voice brain** on Android and choose
**Gemini Live** or **OpenAI Live**. The server lists its configured model first and the app remembers
your selection. Changing models in the app leaves the server configuration intact.

| Voice brain choice | When to choose it |
| --- | --- |
| Gemini 4 Live | Fast turns. The default when Gemini has no configured model. |
| Gemini Live 1 | Turn-based speech in more than 70 languages, with optional reasoning. |
| Gemini Live Duplex 1 | Continuous conversation optimized for English. It can keep listening through its replies and may skip camera actions. |
| GPT-Live 1.2 (OpenAI Live) | Full-duplex voice, plus optional live WebRTC video for Pocket visual coaching when the server environment includes the `webrtc` extra (`jibwing[webrtc]` with `uv tool install`, or `uv sync --inexact --extra webrtc` from source). The default when OpenAI Live has no configured model. |
| GPT-Live 1.1 (OpenAI Live) | Full-duplex voice with on-demand stills through its backend model. |

The configured Gemini model keeps its `OPTICNERVE_REALTIME_THINKING` setting. A different
Gemini model selected in the app uses its own default. See the [voice settings](brains.md).

**Check the camera state on screen.** In three trials using synthetic speech
and simulated cameras, Gemini Live Duplex 1 did not call the requested camera tool. An initial
image reached the provider. An opening greeting and the tool result followed by
its image remain unverified with Duplex. For GPT-Live 1.2, a bounded synthetic API probe
verified WebSocket and live H.264 WebRTC video replies, and mocked-peer gateway tests verified
recording parity. The new Gemini and GPT-Live 1.2 models still need physical recording and
acoustic tests on a real Pocket and phone.

For any of the three Gemini Live models — or for **GPT-Live 1.2** when the server has the
`webrtc` extra installed and `OPTICNERVE_SHARE_IMAGES` is enabled — enable **Share camera views**,
then opt into **Pocket visual coaching** before starting the conversation. After
you call the companion's name, it observes the Pocket's view at up to one frame per second
(periodic stills on Gemini Live, or a live H.264 video stream over WebRTC on GPT-Live 1.2)
and may offer short framing tips when the scene changes. With **GPT-Live 1.2** and coaching on,
the server selects WebRTC automatically; audio-only conversations keep the configured transport.
Periodic images, live video and extra replies increase provider usage (OpenAI bills GPT-Live 1.2
at `$0.07/min` while sharing video vs `$0.05/min` audio-only, checked 2026-12-18). Native
ActiveTrack still handles ongoing tracking.

Coaching pauses while tools run, a spoken confirmation or tracking view is pending,
an explicit glance awaits its response (on Gemini Live), recording is active, image sharing is off,
or the phone is the default AI view. During speech playback, Gemini 4 Live and
Gemini Live 1 pause coaching while Gemini Live Duplex 1 and GPT-Live 1.2 can continue. Returning
to Pocket resumes it. During Pocket microSD recording, GPT-Live 1.2 stops live video immediately
and handles named recording requests over audio-only connections (no video track), restoring live
video coaching when recording stops. Phone glances, settings, histograms, maps, tracking and
recording keep their existing behavior. Only the Pocket preview is observed continuously; phone
cameras remain on demand. The model is instructed to offer advice, not treat observations as
requests to act. Headset, code and authorization-window checks still run in the existing command
path. Server-wide `OPTICNERVE_SHARE_IMAGES=false` disables both image sharing and coaching.

Quiet coaching stays open while Pocket image sharing is enabled, bounded by the
existing conversation and daily time budgets. End conversation stops observation
without disconnecting the Pocket or stopping an existing recording. A failed
capture ends the voice with an error; it does not silently switch cameras or models.
Gemini session resumption and GPT-Live session renewal retain the active coaching setup when still permitted.

### Phone camera views

Android can expose front/rear phone cameras independently of the connected Pocket.
Enable **Allow AI to use phone cameras** (**Settings**, **Phone cameras**) before connecting
and grant camera permission;
the conversation must also allow image sharing. `vision_sources` lists exact camera IDs,
front/back orientation, zoom ranges and the default view. `vision_look` takes a one-time
glance; `vision_route` changes the default for subsequent `look` calls only after a
successful capture. Both take `source` (`pocket` or an advertised `phone:ID`) and, for
a phone camera, optional `zoom` (absolute, default 1). Pocket zoom uses `camera_zoom`.

Phone captures open one Camera2 session briefly, confirm zoom, rotate an unmirrored
JPEG into device orientation, and close it. They do not interrupt the Pocket transport
or save a photo. Permission, freshness, size and conversation image quotas still apply.
Source and zoom accompany each image to the provider. A failed source change keeps
the previous default. The default starts at Pocket for each voice session, with no
continuous phone video. Switching views invalidates pending Pocket target selections;
already-active tracking continues. Pocket action images, maps and `camera_analyze_frame`
always refer to the Pocket, independently of the default AI view.

The phone's **Voice camera commands** options (in **Settings**) apply to both object tracking and
setting changes. Headset microphone/output and spoken-code confirmation can be
enabled independently. **Ask every time** is the default. A confirmed code can
instead authorize commands for 5, 10, 15 or 30 minutes, or one hour. This period
starts at confirmation and is not extended by later commands. It ends sooner
when the conversation ends or audio is changed. During that period, another
voice near the microphone may issue commands too; this is not speaker identity
verification. End the conversation to revoke it immediately.

Setting changes use `camera_set_setting`; when it returns a challenge, the model
must wait for a new microphone reply and use `camera_confirm_command`. It then
repeats the exact approved change with its `request_id`. The phone rechecks the
active audio route and headset policy immediately before writing. Reading settings
and analyzing previews do not require a code. A setting already at the requested
value does not cause a write or an unnecessary challenge.

## Two connection arrangements

**Local camera and phone audio:** the computer connects to the Pocket over Bluetooth
and its Wi-Fi access point. A browser supplies the microphone and speaker, including
earbuds selected by the operating system. The computer needs a separate Internet
connection, such as Ethernet. This arrangement is useful for development and a
nearby laptop; it does not make a camera left at home available to a phone outdoors.

**Android gateway:** the Pocket connects to the phone over Bluetooth and Wi-Fi,
or directly by USB with **Webcam** selected on the Pocket.
The Android app keeps camera packets and video decoding on the phone, and sends
audio, requested still pictures, and camera commands through an authenticated WSS
connection to the computer/server. Cellular data carries the Internet connection;
USB also leaves the phone's ordinary Internet Wi-Fi available.
The phone does not need to run the language model or the Python application.

The eye in the bottom corner of the Pocket's view hides or shows the preview on this phone and
remembers your choice, for both USB and Wi-Fi; tapping the compact panel also shows it again. Hiding it
releases the displayed image and leaves
the camera indicators visible in a compact panel. It does not stop the camera,
tracking, recording, or the separate **Share camera views** setting for the AI.
While hidden, Wi-Fi frames are not compressed to JPEG for the phone's monitor;
requested AI pictures still work normally.

```mermaid
flowchart LR
    Pocket[DJI Pocket 3] <-->|USB or local Wi-Fi and Bluetooth| Phone[Android gateway]
    Earbuds[Phone or earbuds] <-->|Microphone and speaker| Phone
    Phone <-->|Authenticated WSS over Internet| Server[Companion server]
    Server <-->|Existing realtime provider| AI[Conversation and vision]
```

| Phone-to-Pocket connection | Video and framing | Native microSD control | Phone Internet |
| --- | --- | --- | --- |
| Wi-Fi and Bluetooth | Yes | Start/stop with state confirmation | Cellular or an independent route |
| USB Webcam | Yes | Unavailable; recording tools are not offered | Cellular or ordinary Wi-Fi |

USB uses this app's own Android USB host and UVC implementation. USB Camera Pro,
DJI Mimo, root access, and firmware modifications are not required. Close other USB
camera apps before connecting. Receiving webcam video is separate from controlling
the Pocket's original microSD recording; this app does not claim that USB provides
that unverified control.

The camera cannot move its tripod or walk. Changing the physical viewpoint still
requires a person to move it. Native ActiveTrack target selection is available over
Wi-Fi on the Android gateway and the direct PC connection. USB currently exposes
manual framing only; no USB command for native target selection has been qualified.

Over USB the Pocket reports where it points, on its own body: pan 0 is its front
(lens away from the screen), 180 its selfie side, positive to its right; tilt 0 is
level. It may start on either side, so 0 is not "where it started". Every move and
`camera_status` give `pan_degrees`, `tilt_degrees` and `pocket_side`; `camera_status`
also gives `pan_range_degrees`. `camera_aim` points it at such a direction in one call,
one axis at a time. USB turns it from -35 to 215 degrees (measured 2026-11-28; its own
joystick turns farther): a step past that stops where the gimbal stopped and says
`limit_reached`. The Android Wi-Fi connection also reports real gimbal angles and
supports `camera_aim`: it steers each axis using fresh telemetry, then confirms that
it has settled. Its horizontal range is -48 to 225 degrees and the exposed tilt range
is -55 to 90 degrees. The direct PC Wi-Fi driver currently supports relative stick
movements only.

The pan does not turn a full circle. Past the stops lies a blind sector (about 87
degrees over Wi-Fi, 110 over USB) centered near the Pocket's left, its 9 o'clock seen
from the front: the lens cannot point there either way round. At 1x the picture spans
roughly 80 degrees in landscape and 40-50 in portrait, so a direction a little past a
stop can still show near the edge of the picture.

`camera_turn` takes a direction however it was said: a clock hour or a turn in degrees,
counted from where the lens points now (`whose=camera`, "your 3"), from the person facing
the lens (`speaker`, "my 3": their right is the lens's left), or from the Pocket's body
(`pocket`, 12 its front and 6 its selfie side, also the clock of someone behind its
screen). The server reads where it points and turns the pan alone, the tilt staying as
it is, the only way the gimbal can turn, which may be the long way round. A turn of
some degrees to one side ("a bit more to the left") that ends past a stop goes as far as
that stop; when the Pocket's own joystick left the head past an aim's USB stop, it never
sweeps back the other way. A named direction in the blind sector does not move it: the result gives both
stops, how far each misses and how far each turn travels, and the AI asks before taking
one. At a stop, a sideways `camera_turn` gives `past_stop`: the width of the blind
sector beyond it and the `camera_turn` that looks past it from the other side, a long
turn the AI offers before taking. A stop also cancels a turn still queued, about to
start or still reading where the camera points. A Wi-Fi tilt step at its stop (110
degrees up, -55 down) says `limit_reached` however short it is. On a camera that reports its angles every pan goes through `camera_turn`, small
framing nudges included, and `camera_move` only tilts: with both able to pan, a voice
model answered "a bit more to the left" with stick steps of a degree or two.

Requested Android USB and Wi-Fi pictures wait for a new frame. Wi-Fi timestamps
follow each frame through decoding, so a queued older frame cannot be presented
as a new view after a move. Queued moves share one final picture and consume its
image budget only when capture actually starts. Turning image sharing off during
a move preserves the physical movement result and suppresses its image.

### Native digital zoom

`camera_zoom` reads the current factor and limits, or sets an absolute `factor`
from 1 to 4. The model can interpret relative framing requests after reading the
current value; no fixed spoken phrase is required. A changed zoom can return a
fresh picture when image sharing is on. Reading zoom does not capture an image.

Wi-Fi uses the [Pocket zoom command and lens status](https://opencapture.org/openpocketcine/docs/devices/pocket-3/controls/),
with [named topic subscriptions](https://github.com/luisreysan/osmo-client/blob/main/docs/PROTOCOL.md#56-registration-and-live-view)
for current lens position and recording format. Normal Video mode is required:
4K allows up to 2x, 2.7K up to 3x, and 1080p up to 4x. Unknown formats fail before
writing. It does not change capture mode, resolution, color profile, or Med-Tele.
USB reads the camera's UVC absolute-zoom range and step, sets the value, and reads
it back. Wi-Fi requires the exact quantized position and fresh lens/format reports;
the phone link adds its transit bound to the reported zoom age. Both transports
require confirmation of the requested value; they do not
silently crop the preview or repeat a failed zoom command. A zoom invalidates a
previous tracking-selection image because its coordinates no longer apply.

This Companion implementation has offline protocol, boundary, and readback tests.
The prior Windows Pocket driver was physically tested at 2x and back to 1x.
On 2026-11-28 the S25 ran the production Wi-Fi driver against the Pocket in normal
Video mode with a reported 2x limit: 1x, 1.5x (326/217 on the native scale), and 2x
were confirmed, then the original 1x was restored. Report ages were 31–56 ms.
This was a direct driver test without voice or saved camera images. Android USB
zoom, other resolutions, and the conversational zoom workflow still need physical
validation.

### Native tracking

With image sharing enabled, `camera_tracking_view` returns a new image and a
single-use `view_id`. `camera_track` selects a normalized rectangle in that image:
`[center_x, center_y, width, height]`, with x increasing right and y down. A view
expires after ten seconds and is invalidated by a movement, stop, or selection.
The camera performs the tracking; the server does not run a motor-following loop.

`camera_tracking_status` distinguishes native tracking being active from a fresh
visible-subject report. A lost subject is not silently replaced. `camera_stop_tracking`
confirms that tracking is inactive without stopping microSD recording. A manual
movement or `camera_stop` cancels tracking before controlling the gimbal. Closing
the camera session attempts to stop tracking it started, including an uncertain
selection whose acknowledgment was lost.

Ask to follow a person or object in natural language: no exact command phrase is
required. A finger challenge selects the willing person initially. After seeing
the gesture, `camera_track` with `register_subject=true` stores one clear face's
vector only in RAM for this conversation, without a name or database enrollment.
Stopping preserves this reference. A later request to follow the same person uses
`camera_follow_subject`: Python finds their face in a fresh picture locally and
selects it for native ActiveTrack, without another image round trip through the
language model. The speaker does not have to be identified or match that face.
Missing or ambiguous matches fail without switching to someone else.
Before acquisition, the companion asks the selected person to stay still briefly.
After selecting a person, it takes another local image and checks that the native
target region overlaps exactly one clear face, matching the registered reference.
The phone returns the image and telemetry together, with at most 250 ms between
their local receipt times; this bounds drift but is not optical synchronization.
An unverified selection is stopped and reported as a failure; it does not silently
retry. A target replaced on the camera is not confirmed or deliberately canceled
by this cleanup. Image permission is checked again before capture and acceptance.
This checks acquisition, not continuous identity verification throughout tracking.

A new challenge clears the previous reference and selects another willing person.
Ending the conversation clears the vector and temporary selection image; neither
is written to disk. Object tracking uses `camera_tracking_view` with `target=object`
and a target description; it does not register a face. Two independent Android
options, both enabled by default, require a headset microphone plus headset output,
and a spoken confirmation code. Change them before starting voice; disabling both
allows group use on the selected microphone and speaker.

The first view creates a request and, when required, a random two-digit code valid
for 45 seconds after delivery to the voice provider. The brain names the intended object and asks the user to repeat the
code on the normal output. `camera_confirm_command` checks a later **actual user
microphone transcript**, not merely model arguments. A wrong code, changed audio
route, stop, or expiry invalidates the request. Confirmation invalidates the old
image and starts a separate 30-second selection window: capture a new view with the same request ID and description, then select
promptly with `camera_track`, `register_subject=false`, and that request ID.
Without code confirmation, the fast path is one view followed by selection.

The phone verifies actual input and output before capture and before/after native
activation. A route change during activation stops that selection. Bluetooth
SCO/A2DP also require a reported headset/headphone device class; shared speakers,
car audio and unidentified Bluetooth categories do not pass the headset option.
The code helps prevent nearby commands; it is not biometric speaker authentication
or proof that someone is wearing the headphones. An already
authorized native selection continues independently of later voice conversations.
The brain is instructed to use one fresh image and select promptly, or ask for a
distinguishing detail when the object is ambiguous. It must take a new view after
the reply and never guess from an expired image. This new path has offline tests;
voice selection of a moving object remains unverified on physical hardware.
Person selection uses `target=person` after the gesture challenge.
Face matching reuses the installed YuNet and ArcFace
models; a clear, sufficiently large face looking toward the camera is required
when registering or resuming. Clothing can help locate the initial subject but
does not replace the local face match. This session reference is not authentication.

`camera_subject_challenge` generates a fresh random number from 1 to 10 for a
voluntary finger gesture, using both hands if needed. It also checks the actual
phone audio route. When an available headset is not yet the output, the companion
can offer to switch before announcing the number. `voice_status` checks both
Android's communication device and the playing audio track; a merely connected
headset is not reported as the active output. A Bluetooth SCO device might also be
a shared hands-free speaker: `headphones_confirmed=false` means the companion must
ask whether it is personal headphones before describing the number as private.
A route can change later, so this
gesture is a practical way to locate the requester, not secure authentication.
The S22's speaker route was checked before its first audio sample and again after
silence, using the production audio class without starting microphone capture.
Both checks reported the phone speaker. A later S25 voice trial used Buds3 Pro;
the user heard the gesture challenge through the earbuds.
Visual selection and the gesture tool are absent for voice models that cannot
interpret images; tracking status and stopping remain available.

The Wi-Fi protocol uses [A6 selection, A5 polling, and 02/89 subject reports](https://opencapture.org/openpocketcine/docs/protocol/commands/).
On 2026-11-28 a real Pocket accepted two object selections, physically centered
the first without software steering, and confirmed cancellation. Both small-object
locks were later lost. This establishes native selection and state feedback,
not sustained person-following quality or a completed voice-to-follow trial.
The Android integration also passed a bounded Galaxy S22 Ultra test using its production
camera classes: fresh stills were 72–73 ms old, native selection confirmed a visible
target, and an explicit stop confirmed tracking inactive. This was a stationary-object
test, not a voice trial or a person walking through a scene.
A later S25 trial with Claude Opus 5.5 through ElevenLabs completed the finger
challenge and native person selection. The user confirmed that the Pocket followed
them walking left and right, then stopped after a spoken stop request. Local face
reacquisition and its RAM-only session reference have offline coverage but still
need broader human trials; the existing matching thresholds are not calibrated on
this Pocket's images. In the next S25 trial, the user requested resumption with
different wording after unrelated conversation, with the phone preview hidden.
The first attempt while moving selected another region and then lost the target;
the requested second attempt while still followed correctly. The new post-selection
face check and stillness guidance address that observed failure, with offline
coverage; their physical validation is pending. Switching between two people and
the FT (Selfie) behavior also remain pending. No FT setting was changed in this trial.
The S22 Exynos hardware decoder returned only a few frames from hundreds of complete
video units containing the camera's auxiliary SEI/AUD NALs. The preview now excludes
those NALs and parses DJI's
unescaped private metadata by its declared fixed layout; parameter sets and picture
slices remain intact. The hardware decoder then delivered continuous video. Native
microSD recording is independent of this monitoring-stream normalization.
The YUV-to-NV21 copy reads rows from the decoder buffers instead of reading each
byte separately. Six paired 1280×720 conversions on the S22 produced identical
pixels and took 4.5–6.8 ms instead of 154–177 ms. This measures the conversion,
not total stream latency. Unit checks cover cropped and padded direct buffers,
planar and interleaved chroma, and a final row without trailing padding.
With this conversion and connected-device foreground ownership, a locked-screen
S22 run completed 489.59 seconds and decoded 14,657 frames. The maximum preview age
in 16 samples was 504 ms, and a requested still after six minutes was 83 ms old.
No video-frame drops were reported; recording and native tracking stayed inactive.
The session closed cleanly. This qualifies a bounded local camera-class test,
not the complete phone/server/voice path or hours of unattended use.
`camera_selfie_tracking` reads FT (Selfie), or changes it when `enabled` is supplied
as a boolean. For example, ask to enable face tracking when entering selfie mode.
The setting stays on the camera after disconnecting. A change is confirmed by a
new parameter read; an acknowledgment alone is insufficient. It does not turn the
camera around, select a particular person, or confirm an active face lock.

FT (Selfie) is camera TLV parameter `0x0024`, identified in the installed Mimo
implementation. On this Pocket, `02/8E` GET `00 01 24 00` returned
`00 00 01 24 00 01 <value>`. SET `01 01 24 00 01 <value>` accepted `00` and `01`,
with matching independent readbacks; the hardware test restored the initial Off
setting. This qualifies reading and changing the setting, not face acquisition
when rotating into selfie mode. Face Auto Detect and Selfie Flip/mirroring (`0x0038`)
remain separate features. No USB extension control for these settings is exposed.

The native selfie rotation (`04/4C FE 09`) was also tested: it changes the facing
bit in `04/27` and rotates between roughly 0 and 180 degrees. The normal stop
command did not interrupt that native rotation. A voice control for this command
is therefore not exposed as a cancellable movement. Pointing to 180 degrees with
`camera_aim` does not itself change that native facing bit. Bluetooth-only reads
of FT did not receive a response in the bounded test.

## Install and run the server

A product built on the engine runs this same server through its own command, with the
same options. From an engine checkout:

```powershell
uv sync --inexact --extra companion --extra realtime

# Android owns the camera connection.
uv run opticnerve companion --gateway --provider gemini --max-minutes 10

# Alternatively, discover and connect a Pocket directly to a Windows computer.
uv run opticnerve companion-discover
uv run opticnerve companion --ble-address YOUR_POCKET_ADDRESS --provider gemini
```

The server binds to `127.0.0.1:8765` by default. A browser on that computer can use
`http://127.0.0.1:8765`. A remote phone needs a trusted HTTPS/WSS endpoint. Use your
own TLS reverse proxy to this loopback service, or supply `--tls-cert`, `--tls-key`,
and an explicit listening IP. Plain HTTP outside loopback is refused.

Publish only this authenticated companion endpoint. Do not publish camera RTSP,
ONVIF, go2rtc, STT, or Ollama ports. A temporary HTTPS tunnel can be used for an
attended development test; its lifetime is separate from the companion session.

The private pairing token is generated in the bridge home's
`runtime/companion.token`. Its value is never printed. To prepare a file for Android:

```powershell
uv run opticnerve companion --gateway --provider gemini `
  --public-url wss://YOUR_SERVER/session `
  --pairing-file C:\PRIVATE_FOLDER\pocket-pairing.json
```

Transfer that file privately and choose **Import pairing file** in the app.
Delete any transferred copy in shared storage after importing. It authorizes access
to the companion; never put it in Git, an issue, or a chat. API provider keys stay
on the server. The app saves the imported pairing in its private internal storage,
with Android backups disabled. **Forget**, under AI server, removes it after disconnecting.
The file contains only the server URL and token. A protocol update needs matching APK/server builds,
not a new pairing file; re-export only when the URL or token changes.

Existing bridge configuration supplies the voice provider credentials. Companion
conversations use a separate `companion` place and do not inherit the indoor house
map or that place's conversation history. Connecting a camera does not open a paid
voice connection. **Start conversation** enables listening for the name. The default
limit is ten minutes of connected voice time across conversations, with a ninety-second
idle limit per conversation; both are configurable. Waiting for the name uses no paid
voice connection and does not consume this limit.

The companion recognizes nobody, so its memory holds facts about the `companion`
place only: it keeps one when asked and cannot keep facts about a person or itself,
or forget by voice. `opticnerve memory forget ID` deletes a fact on the server.

Before listening, the server checks local name recognition and every brain it offers
(keys, model, voice, transport and image support), without any network call, so a
mistake fails at home rather than outdoors. A `--provider` other than the configured
one starts from its own default model, voice and the WebSocket transport.

Say the configured companion name to open a conversation.
Then speak freely across turns without repeating it. This reuses the existing
`live --open-on name` attention check and realtime conversation engine. After a
goodbye or idle timeout, it waits for the name again.

Native recording changes an enabled voice to single requests. Once the Pocket reports REC, the
server closes the paid voice connection after the current action and reply. Between requests it
checks the start of each new phrase locally. Pause briefly, then begin with the configured name.
Only that phrase reaches the voice provider; later narration and proactive coaching stay out of
the exchange. The next addressed request carries the recent conversation and local camera state.
With the OpenAI Realtime GA adapter, connected voice segments also request input transcription
so the next connection can recover the user's side of the conversation. This can add transcription
usage during active voice. Local standby opens no voice or cloud transcription connection.
The local detector follows the noise floor. It checks up to the first 1.5 seconds
for the name. A 0.6-second pause ends the admitted phrase, with a 30-second input
limit if sustained noise masks the pause. Pause before resuming narration.
For a confirmation during REC, pause and begin the answer with the name too.
The original deadline still applies. A requested image can accompany an authorized
action. Duplex receives silence during the remaining reply. A pause in its captions
or a brief idle report during your phrase cannot authorize another request.
Stopping REC restores an already opened conversation without another name. Manual recording alone
never opens voice, and ending voice on the phone also ends local listening.
For in-process Whisper on a busy CPU, add `--listening-cpu-threads 2` (or `1`) to the server
command. This limits inference threads while checking names and keeps the selected model.
Fewer threads leave more processor time for other apps but may delay recognition. In REC, the
server skips phrases already queued for over five seconds before recognition can start.
Stopping REC takes effect even if the last name check is still running.
Protocol 10 adds the gateway's `recording_state {recording}` message. During voice, Android sends
a change reported by the Pocket before the next microphone packet on the same connection. The
browser's locally connected Pocket reports changes from its telemetry reader.

You can interrupt it like any person: say its name or simply start talking while it
speaks. The phone's communication audio cancels the voice it plays, so the microphone
reaches the provider except during an explicit local audio check, and the provider's own speech detection cuts the
reply (no volume threshold, no stop phrase). Ask it, in your own words, to talk
through the phone or back through your earbuds: `voice_route` moves its voice and
hearing between the phone's speaker and microphone and the connected headset during
the conversation, once Android confirms the switch. The next voice starts on the route
chosen on the phone again.

Voice and camera are separate. A voice failure (provider error, a stalled audio
link, a phone call taking the audio, the time limit) ends only the voice: the
phone shows why, the camera stays connected, a recording keeps running, and
**Start conversation** opens a new voice. **End conversation** does the same on
purpose, at any stage, also while the server is still preparing the voice. A call
(its ringtone first), a voice assistant or another app that takes the phone's audio,
or Android silencing the app's microphone, ends the voice; a notification or a
navigation prompt only lowers it. Failing to open the phone's audio, such as a
selected headset that has disconnected, also ends only the voice. Only Disconnect,
a lost phone, or a camera without fresh state for ten seconds ends the camera
session. Nothing reconnects automatically.

The existing local Whisper or local HTTP recognizer checks the opening speech;
missing local recognition is an error. Use `setup --hearing` to configure it
(`--extra local-stt` supplies in-process Whisper). This adds initial buffering and
transcription time only when opening. It is an attention check, not speaker
verification: once open, overlapping voices can reach the model, and TV speech
saying the name can also activate it. Earbuds reduce acoustic overlap.
The recognizer runs on the server: the phone streams microphone audio there while
waiting, but that audio is not forwarded to the cloud conversation provider.

## Recording audio checks

On Android, ask naturally whether the sound is suitable for the intended take.
The `audio_check` tool defaults to `microphone=phone`: a dedicated built-in phone
input using Android's `VOICE_RECOGNITION` source. It is opened just for the sample,
then the original conversation input is restored. Use `microphone=conversation`
explicitly to assess the active phone/headset voice path instead. The assistant
announces the selected source; an unavailable input fails without switching to
another one. Both modes work independently of a USB or Wi-Fi camera connection.
Android reports the actual recording
input (phone, Bluetooth, wired, USB, or other), its format, and a configuration
revision. A connected headset or a selected speaker alone is not proof of which
microphone is recording. The report distinguishes the requested `source` from
Android's `effective_source`, and lists client/device effects reported by Android.
A different effective source or reported effects adds an explicit warning; asking
for a source alone does not prove that its expected processing was applied.

The assistant explains the task before starting:

1. **Background:** remain quiet for 30 seconds, or 60 seconds for intermittent noise.
2. **Speech:** speak normally for 10 or 15 seconds at the intended microphone distance,
   keeping the same input and placement. This needs a background measurement from
   the last five minutes with the same input configuration.
3. Discuss the measurements and try a practical adjustment when needed. Measure
   again after moving, changing the microphone, or changing the recording setup.

The tool waits for the assistant's short explanation to finish. During the sample,
audio goes to local signal processing on the Companion server and is withheld from
the voice model. Spoken commands are unavailable during that window; **End
conversation** cancels it. The model receives measurements, not the sample audio.
The existing paid voice connection remains open, so this time still counts toward
the conversation and daily limits. There is no additional inference call for analysis.

Measurements include RMS and sample peak in **dBFS**, full-scale sample percentage,
100 ms level percentiles, level variation, repeated rises at least 10 dB above the
10th-percentile level, flat-window percentages, and energy by frequency band. These are relative digital
levels, not calibrated ambient **dB SPL**. Digital silence is rejected rather than
reported as a quiet room. Microphone/configuration changes, missing audio, and
assistant playback during sampling invalidate the check. Samples are held only in
RAM; the baseline keeps metrics, not audio, and is forgotten when the conversation ends.

Android documents `VOICE_RECOGNITION` without automatic gain or noise suppression;
the dedicated recorder enables no app audio effects. This is not a claim of
calibrated or guaranteed `UNPROCESSED` hardware: the S25 does not advertise that
separate capability. Its actual input must be a built-in phone mic. The tool keeps
the original conversation recorder open, multiplexes the selected input onto the
existing PCM connection at the voice provider's rate, and restores ordinary input
before the voice model can receive audio again. A failed restoration ends voice.
The dedicated capture has an 80-second phone-side limit and is also closed when
the conversation audio closes.

In `microphone=conversation`, the report states whether app echo cancellation is
enabled; automatic gain, noise suppression, Bluetooth bandwidth, or device
processing may change the result. Flat or digitally censored quiet windows are
flagged instead of interpreted as silence. In either mode, frequency analysis is
limited by the reported sample rate, and the speech/background level difference is not
isolated voice SNR, a transcription check, or proof of intelligibility. Neither a
successful transcript nor a low digital noise reading establishes production quality.
Results do not describe another microphone, the Pocket's microSD audio, or another
recording app. Frequency bands cannot identify traffic, wind, or nearby people by
themselves, and no universal dBFS threshold classifies an environment as quiet.

Recording input from the Pocket or an external microphone and controlled
speech/intelligibility checks are not part of these tools. The surroundings tools below can inspect candidate
positions; seeing a park does not prove it is quieter. Moving the Pocket's gimbal
does not move the phone mic: remeasure at the candidate position before claiming
an acoustic improvement.

Technical references: [Android audio sources and processing](https://developer.android.com/media/platform/mediarecorder),
[calibrated smartphone sound measurement research](https://stacks.cdc.gov/view/cdc/203482),
[microphone distance and reflections](https://service.shure.com/articles/en_US/Knowledge/critical-distance-and-microphone-placement),
and [common recorded-audio problems](https://downloads.izotope.com/docs/rx6/68-audio-problems/index.html).
Synthetic signal tests verify the measurements, and simulated sessions cover
cancellation, route changes, output contamination, and withholding the sample from
the provider. Android build and unit checks pass. Human voice acceptance remains a
separate test; do not treat a synthetic recording as evidence of intelligibility.
A 60-second S25 phone-microphone capture through production `PhoneAudio` and
`AudioCheck`, using a local test transport and no voice provider, completed in
60.848 seconds; signal analysis took 251.92 ms on the server. Android confirmed the
phone input at 16 kHz and enabled echo cancellation. This was uncontrolled room
sound, not a silent-background or intelligibility test. Many quiet windows reached
the digital measurement floor, so the check must flag possible suppression/muting
instead of calling the environment quiet. The sample audio was not saved.

The integrated dedicated-input S25 trial also captured 60 seconds: 61.120 seconds
total and 264.13 ms for analysis, with zero constant 100 ms windows. A separate
physical configuration check confirmed requested/effective `voice_recognition`,
no reported client/device effects, and no app AEC on the dedicated phone input.
Afterward both requested/effective source returned to `voice_communication` on
the original input, with its AEC and reported effects restored. These are capture
and restoration checks without a paid provider; natural spoken tool use and human
judgment of recording quality remain separate acceptance tests.

## Surroundings and filming spots

The Android gateway offers a temporary surroundings map over either USB or Wi-Fi.
Ask naturally to scan, label useful places, or look again toward a named landmark;
the conversation model interprets the request, with no fixed command phrases.
Scanning is explicit, never automatic during ordinary conversation or filming.

- `camera_scan` takes six level views between pan -30 and 210 degrees, confirming
  each movement and obtaining a new frame. It returns to the starting head position
  on success. A stop, disabled vision, or failure stops where it is and discards
  the incomplete scan. Keep the support still. Use 1x zoom and disable FT (Selfie)
  first; the tool reports those requirements instead of changing them silently.
  Manual movement stops native following. It does not stop microSD recording.
- The current conversation model sees one numbered overview and calls
  `camera_tag_places` with labels, image boxes, and short filming notes. There is
  no additional labeling provider or cloud call. The C210's object parser and
  person/landmark classification are reused. People supply exclusion boxes only,
  without identities or descriptions; they never become selectable places.
- `camera_places` lists the labels and their historical source views. Clear them
  with `clear=true`, including while image sharing is off. Clearing also cancels
  a queued or active scan without canceling an unrelated subject selection.
- `camera_look_at_place` returns to a labeled place's source view and supplies a
  fresh image. Local SIFT background landmarks, reused from C210 mapping, check
  that the framing still resembles the reference. People and screens are excluded
  as anchors. An unclear or changed reference clears the map and reports failure;
  the fresh image is still available for discussing what is actually there now.

The view map deliberately does not assume that the Android Wi-Fi preview shares
the calibrated Windows USB lens geometry. It points to the frame containing a
landmark, not necessarily its precise center. Recheck the actual landmark, light,
available space, and composition from the fresh image before advising where to
stand. Positive source-view bearings mean right relative to the camera at scan
start, not the person's right. This is a partial survey, not a 360-degree panorama,
a 3D map, distance measurement, or a verified walking route. A visual match cannot
prove the support stayed at exactly the same physical location. Clear and rescan
after carrying the camera or changing its lens/mode.

Source images and labels stay in server RAM for the conversation, for at most
15 minutes, and are dropped on clear or conversation end. Relabeling replaces
place identifiers, so an older identifier cannot silently name a different thing.
Local conversation summaries retain only the label count, not boxes or notes.
The overview and revisit image use the normal image-sharing permission and image
budget; the selected provider receives them as normal conversation images.
No microphone is sampled by these tools. Acoustic improvement needs a separate
`audio_check` at the candidate location with the intended microphone.

Validation: a physical S25/Wi-Fi scan captured six views and returned to its
starting framing in 30.578 seconds. After the overview was inspected and labeled
through a local test harness, revisiting the Christmas-tree view took 3.828 seconds;
557 background matches covered 51.1% of the frame. The original 180/0-degree head
position was restored to 179.8/-0.2. This exercised production `PocketLink` and
`SceneMap` through a local test transport, without a paid voice provider.
Synthetic scenes and simulated realtime sessions cover labeling, changed/unknown
references, expiry, cancellation, image budgets, and clearing with vision off.
USB uses the same tools and absolute-aim driver; a physical USB scan has not been
recorded yet.

## Suggestion pictures

`show_suggestion` lets every voice brain that can see show what it suggests as a
photo-like picture on the phone: how to sit, stand or pose, where to place yourself,
or a better spot. An image model edits a fresh Pocket still, asked to keep the same
people, place, camera, framing and light, to change only the pose or placement, and
to add no text or graphics. With a `scan_id` and `view_id` from `camera_places`,
that surroundings-map view is edited instead, and the current still goes along as a
second photo showing who to place there. The model makes one when asked, or offers
it in one short sentence when a picture would help more than words and makes it on
a yes; after a no it does not offer again.

The owner picks the image model on the server:

- `OPTICNERVE_SUGGESTION_PROVIDER`: `off` (the default; the tool is not offered),
  `gemini`, `openai` or `elevenlabs`, with that provider's API key. A missing key
  stops the server at start; no other provider stands in.
- `OPTICNERVE_SUGGESTION_MODEL`: empty for `gemini-nano-banana-2.1` (Gemini API
  `generateContent`), `gpt-image-2.6-sunburst` (OpenAI `/v1/images/edits`), or
  `gemini-3.1-flash-image` through ElevenLabs' image flows API.
- A ChatGPT plan token cannot generate images: OpenAI needs an API key.

Drawing runs beside the conversation. The tool takes the still, answers at once that
the picture is being prepared (the model says so and goes on talking), and a later
written note tells the model that the picture is on the phone's screen, with its
size and time, or why it failed. One picture is made at a time; ending the
conversation drops one still in progress. The still is taken under the normal
image-sharing rules, and image sharing is checked again right before the still is
sent; once the image model has it, turning sharing off does not recall it. It is not a look: it does not count against
the picture budget. A brain without images (xAI) does not get the tool.

Protocol 9 adds the server-to-phone command `suggestion_show {jpeg}`: a base64 JPEG
of at most 1.5 MB and 1600 pixels on its longest side. The server sends only a whole
JPEG; the phone checks that it is one and answers `{shown, width, height}`; the phone cannot send this
command to the server. The app shows the picture over the Pocket's view, marked
*AI suggestion*: a tap shrinks it into a corner (42%) to compare with the live view,
another enlarges it, and ✕ closes it. It stays inside the viewfinder, so the stick
and the recording controls stay usable in portrait and landscape.

Privacy: the still, and a map view when one is used, go only to the chosen image
provider under the owner's account. The stills and
pictures stay in memory on the server and the phone; nothing is written to disk.
Pictures are generated illustrations, not photos of what is there.

Validation: the three default models each edited a real Pocket still faithfully in
12 to 15 seconds (same person, room and light; a pose on the armchair), and Gemini
also placed the person from a second photo into an empty-room view. On the S25 with
the Pocket over Wi-Fi, a local test harness drove the real server, gateway, tools and
Gemini with voice disabled: the picture reached the screen 15 seconds after the
request, with the model's note; tap to shrink, landscape (the picture comes back
after the rotation) and ✕ were checked, and with image sharing off the tool was
refused without a still. Not yet checked: a spoken request through a real voice
brain, a placement from a real scan, and USB.

## Voice brains, Claude included

The voice adapters available through this command are Gemini, OpenAI, OpenAI Live,
xAI and **ElevenLabs Agents**. With ElevenLabs, their platform runs speech recognition,
the LLM and speech synthesis; the LLM is a setting, so Claude can be the companion:

```powershell
uv run opticnerve companion --gateway --provider elevenlabs --model claude-opus-5-5
```

`--model` is the agent's LLM (default `claude-opus-5-5`); `--voice` is one ElevenLabs voice ID
for the whole conversation. Otherwise `ELEVENLABS_VOICE_ID_EN`, `ELEVENLABS_VOICE_ID_ES`,
and the other ElevenLabs language codes select each language's voice, ahead of the shared
`ELEVENLABS_VOICE_ID`. A product can supply language defaults when no shared voice was selected.
Fixed and automatic language modes use the same map. Unconfigured languages keep the provider's
default unless a shared voice was explicitly set. `voice_say` receives the phrase's language and
uses its configured ID for its separate TTS request; it fails before TTS if no ID is available.

Whatever `--provider` is, the phone may pick another brain under
**Voice brain** before each conversation, and remembers the choice. It goes in up to three steps:
the family (**Gemini Live** and **OpenAI Live** when their keys are configured, **ElevenLabs Agent**
with `ELEVENLABS_API_KEY`), then the model for Gemini Live. For an agent, choose its provider
(Claude, GPT, Gemini, Qwen...) and the model, newest first. The server reads
the agent LLMs from ElevenLabs once when it starts (`GET /v1/convai/llm/list`) and offers the
current ones that call tools; a model that takes no pictures is marked *voice only* and the phone
does not offer image sharing with it. The brain given with `--provider`/`--model` comes first and is
offered even when ElevenLabs no longer lists it. During a conversation the phone shows the
image-sharing setting the session holds. Every brain can change it when you ask, in any
words ("close your eyes", "you can look now"); when the request is unclear and privacy may
be at stake it turns images off first and asks afterwards, and the phone shows the change.

The bridge creates one agent per audio format, language mode (one language, or following the
speaker), LLM, voice configuration and set of tools, and one client tool per bridge tool in the ElevenLabs workspace, keeps
their ids in the bridge home (`runtime/elevenlabs-agents.json`) and updates them only when their
configuration changes: an agent is a stored configuration, so this costs nothing per conversation.
A fixed language is sent with each conversation; an agent that follows the speaker has the built-in
`language_detection` tool and a preset for each language it may switch to. The instructions, with the
memory of the place, travel with each conversation. Camera tools run on the bridge as
client tools; `look` uploads the still to the conversation and sends it as a multimodal
message after the tool's result. `skip_turn` lets the agent stay silent when speech is not
for it. The agent keeps the three most recent image attachments in its visual context;
ElevenLabs replaces older ones with short summaries. The total upload count is not capped
at the provider's default of ten, so a long camera conversation can keep receiving fresh
views. This limits visual context, not the provider's stored conversation history.
The bridge's session duration, idle timeout and daily budget still apply. ElevenLabs
bills agent minutes, file uploads and the underlying LLM usage.

Web search: Gemini Live, Grok and OpenAI Live search on their own. ElevenLabs agents (Claude
included) and OpenAI Realtime have no search of their own (their APIs offer none, checked
2026-12-04), so they get a `web_search` tool answered by your ChatGPT plan (`gpt-6.2-sol` with
its web search, about 6 seconds) when the server is signed in with `chatgpt login` (it needs
the `chatgpt` extra). The server says at startup whether they have it.

[Long-conversation continuity](realtime-continuity.md) renews ElevenLabs and
GPT-Live sessions at quiet boundaries, preserving the local conversation and
camera state. Gemini keeps its native session resumption. The same engine behavior
applies to the C210; confirmation windows and daily spending limits are not reset.

Live check (2026-11-27, synthetic Spanish speech, simulated camera, Claude Opus 5.5): the
agent understood three requests, called `camera_move` and `look`, described the picture it
was sent during the voice conversation correctly, and closed with `end_conversation`.
About two seconds from the end of a request to the first words; about seven seconds for
a `look` answer, most of it uploading and reading the picture. The later S25/Pocket
voice-to-tracking trial is described under Native tracking above.

The companion does not provide an outdoor MCP endpoint for external coding agents.

## AI language and custom instructions

Settings, **AI** on the phone holds two choices sent with every Start conversation:

- **AI language**: *Match how I speak* (the default) answers in the language each person speaks
  and switches with them; or one of 34 languages and variants, which the AI then always answers in.
  Chinese is not offered. The name check on the server listens in the chosen language, or in
  `OPTICNERVE_LANGUAGE` while following the speaker. Gemini and OpenAI take the language from
  their instructions; an ElevenLabs agent also sets its speech recognition and voice by it.
- **Custom instructions**: up to 1,500 characters of plain text for the AI's character, tone and
  advice ("you are a World of Warcraft elf", "call me Sam", "tips for cooking videos"). They follow
  the product's instructions, between two marks the text cannot forge, and change none of its tools,
  safety, privacy, consent or confirmation rules, nor the language.

Before a conversation follows new custom instructions, a capable model checks them in writing, with a
single verdict: preferences of any kind pass; text that tries to reveal or
override the instructions, act unasked or secretly, hide words with invisible characters, or harm
people does not. The phone asks for the check as soon as they are saved while connected, otherwise
at the next connection; a conversation checks them at the latest when it starts. The model is fixed in
the code (`REVIEWERS` in `opticnerve/companion/preferences.py`), by the voice brain the phone chose, and
never chosen in the app, where a weak one could be picked to let a tricky text through: Gemini Live is
checked by `gemini-4-hydrogen` and GPT-Live by `gpt-6.2-astra`, through their text APIs with a JSON verdict
and low reasoning effort (a few lines need little; `gemini-4-neon` judged as well but answered in 23 to 124 s);
an ElevenLabs agent by `claude-opus-5-5` when its LLM is Claude and `gpt-6.2-astra` otherwise, as an
agent of the same workspace with the verdict tool as its only bridge tool. A brain without a reviewer (Grok) cannot start
with custom instructions until one is added there, even if another reviewer accepted the text.
Each text is checked once per reviewer: the verdict is kept in the bridge home
(`runtime/custom-instructions-reviews.json`, keyed by a hash of the rules, reviewer and text, never the text).
Changing the rules checks every text again; changing one reviewer affects only that reviewer's verdicts.
A check that fails or gives no verdict never
counts as accepted. The phone shows *Checking*, *Not accepted* with the reason in the language of
the text, or nothing once accepted; not accepted instructions stop conversations from starting
until they are changed or cleared.

Protocol: `start` carries `ai_language` (`auto` or a code) and `custom_instructions` (a string,
empty for none). `review_custom_instructions {id, text, brain}` asks for a check by the reviewer of the picked
brain's provider, answered by `custom_instructions_review {id, ok, accepted, reason}` or
`{id, ok: false, error}`; a conversation that checks them at start sends the same answer with id
`start`.

## Questions about the app

A product can ship a guide for its AI: Jibwing's is a folder of short English Markdown
articles (`src/jibwing/help/`) named by `help` in its profile. Every voice brain then gets
`app_help`, which finds the best articles for a few English words, or opens one by its id,
and answers in the conversation's language. Ask what it can do, where a setting lives
or what to try ("can you check the sound here?", "how do I hide the preview?"). Its
instructions let it mention a feature that would clearly help with what you are doing,
in one sentence, without starting to talk just to suggest one. The articles are checked
when the server starts (header, short answer, related ids), so a broken one fails at home.
They say only what the app documents; when nothing covers a question, the AI says so
instead of inventing a menu. The guide is updated on request or after notable changes,
so it can lag behind small interface tweaks.

## Android app

The native Android client is Jibwing's app: its build, screens, setup, audio routing and network
binding are in [its guide](https://github.com/jordicor/jibwing-ai-cameraman-for-solo-creators/blob/main/docs/app.md). The web
audio client instead requires its page to remain in the foreground; it is not an iOS camera gateway.
An iPhone can use that web audio client with a computer-connected camera. Direct iPhone-to-Pocket
bridging needs a native iOS implementation and has not been implemented.

## Conversation audio tools

A native client that reports its audio devices (Jibwing's Android app) lets the model route the
conversation's microphone and speakers. The model receives the initial confirmed audio state
and has three tools:

- `voice_status`: current input and default output, plus available physical endpoints.
- `voice_route`: change `input`, `output`, or both using their returned keys. An omitted
  endpoint stays unchanged. Successful changes persist for the next conversation.
- `voice_say`: speak a specific phrase once on an available output, then restore the
  default speaker. Normal queued speech waits; the selected microphone keeps listening.
  Stop and speech interruption cancel the phrase. Consecutive calls can address
  different speakers without changing the default selection.

`voice_say` uses one additional ElevenLabs TTS request with the configured voice,
without another language-model call. It requires an ElevenLabs key and voice and is
limited to 400 characters / 30 seconds. The words and PCM are not cached to files.
For ElevenLabs conversations, device changes also send a silent `contextual_update`;
other providers receive the initial state and explicit tool results. Refresh
`voice_status` before making routing or privacy decisions.

An earpiece or headset is a personal output, not a guarantee that nobody nearby can
hear it. Generic Bluetooth call/media endpoints may be shared speakers. The model
asks before treating one as private and waits for the person to place the phone at
their ear before speaking a private tracking challenge through its earpiece.

## Recording, connection loss, and data use

The phone or earbud microphone is for the AI conversation. A native microSD video
uses the Pocket's selected audio input; this app does not inject the phone's audio
into that recording or save a separate phone audio track.

Recording tools require both command acceptance and a fresh, stable camera-state
confirmation. Acknowledgment alone does not mean a file has finished saving.
Wi-Fi movements are limited to two seconds and end with a neutral stick command. Stop
cancels a queued movement as well as an active one. The server reports the camera state,
or that it is late, every second, even while a status request is still waiting for the
phone. A server silent for ten seconds ends the Android session, neutralizes movement,
and attempts to stop recordings started by that session. Camera commands expire two
seconds after the server sent them; the phone measures that on the server's own
monotonic clock, learned from the requests, so the computer's and the phone's wall
clocks need not agree. Only microphone audio is limited by a slow uplink: a stop, a
camera reply and playback reports always pass. A refused or failed camera command is
shown and the session goes on, also in the web client. A failed local camera link makes the recording outcome uncertain:
check the camera rather than assuming it stopped. Commands are not automatically
reissued after an uncertain outcome, and sessions are not silently reconnected.
The local UDP transport can transmit the exact same numbered packet up to three
times, within 600 ms, to recover packet loss. It fails if the camera does not
acknowledge it; it does not create a new recording command.

The phone sends requested JPEG stills instead of uploading the full live preview.
Audio currently uses mono PCM16. At 16 kHz input and 24 kHz output, continuously
active audio in both directions is about 288 MB per hour before transport overhead
and still pictures. Actual output traffic depends on how much the AI speaks.
The Pocket still generates a local preview over the chosen USB or Wi-Fi link; a validated low-power mode is
not yet available. Battery savings have not been measured.

DJI's [May 2024 release notes](https://dl.djicdn.com/downloads/DJI_Osmo_Pocket_3/RN/20241126/DJI_Osmo_Pocket_3_Release_Notes_en.pdf)
added **Never** under Auto Power Off in firmware 01.04.08.02. Check the camera's
firmware and menu if this option is missing. The companion does not update firmware.

## Validation boundary

Native Android USB was tested on the S25 with USB Camera Pro stopped. A standalone
hardware probe received and decoded 361 MJPEG frames at 1280x720 in 12.021 seconds
(about 30 fps; maximum frame gap 103 ms). A bounded three-degree pan and return
passed with USB position readback. The integrated driver subsequently passed a
90.044-second run with 2,688 complete JPEG frames and a maximum sampled preview
age of 60 ms. The normal Android app also delivered a fresh requested picture and
camera state to the PC server over its explicitly selected cellular route, without
opening a microphone or paid voice connection. That session lasted 216.8 seconds,
including more than two minutes with another app in front, followed by a fresh
server-requested image and a return to the active companion screen. A separate
121-second session using USB plus the phone's Internet Wi-Fi also passed. These
are bounded tests, not hours of outdoor or screen-locked qualification.
The current Android build, JVM unit suite, and lint pass.
Human voice validation and the final integrated USB movement behavior remain
separate checks. USB native microSD recording control and USB audio input are not
implemented.

The driver initializes and closes its bulk video stream explicitly, assembles
small USB transfers using UVC frame identifiers, and rejects incomplete JPEGs.
USB status freshness comes from incoming video; it does not report invented battery,
recording, or head-position telemetry. Explicit movement reads the actual position.

USB framing changes one axis at a time, checks the camera's reported position,
and rejects targets beyond its physical travel. A move ends when the head is within
a quarter degree of the target, or has stopped within three degrees of it: the
gimbal settles a few degrees short at steep angles on Windows USB. The result
reports the angles actually reached. This settle rule is not yet checked on Android. Its advertised -90-degree tilt
minimum is restricted to the -65-degree envelope previously verified on this
Pocket over Windows USB. A failed or canceled move stops at the current position.
The live preview remains local; only requested stills cross the server connection.

Verified so far: direct Windows Bluetooth pairing and Wi-Fi joining; 1280×720
Pocket preview; short bounded gimbal movements; native microSD recording state
transitions and storage consumption; offline protocol and session tests; Android
APK build/JVM tests/lint; isolated browser layout, picture, and bidirectional audio
transport with simulated providers. A real Galaxy S25 Ultra connected the Pocket
to the server through its cellular LTE route, decoded the preview, moved the head,
and started/stopped a native recording with fresh saved-state confirmation.
Received UDP acknowledgments also confirmed the neutral movement packet.
The single test recording was downloaded completely from the camera: 144,062,134
bytes, 14.85 seconds, HEVC 3840×2160 at 60000/1001 fps and stereo AAC at 48 kHz.
Its entire video and audio streams decoded without errors. This is the original
microSD video, separate from the 720p monitoring feed.

A two-minute Gemini trial used the real phone microphone/output and a Pocket
image. It exposed unwanted room speech, prompting reuse of the existing name-only
conversation opening. Local integration tests verify unaddressed speech is ignored,
follow-ups do not need the name, goodbye and idle rearm, and provider failure stops.
Known synthetic Spanish speech through real local Whisper also passed: a 63-second
conversation preserved its long final passage without another name check. This is
not an accuracy benchmark. A further 75-second real Gemini trial with synthetic
speech and a simulated camera passed four turns: ignored unaddressed speech,
opened on the name, answered the final detail of a longer unnamed explanation,
executed a simulated framing adjustment, and closed on goodbye. Phone validation
of that opening is still pending.
Direct camera controls located and framed a Christmas tree; that was
an operator-controlled test, not a successful autonomous voice search.

A 40-minute, 8-second S25 preview-only run passed with the camera's auto-off set
to 30 minutes: no movement, recording, or AI calls, and 72,150 received frames.
Normal Bluetooth/UDP keepalives and status requests remained active. This verifies
that particular active-link arrangement, not a bare Wi-Fi association or battery
savings. An earlier run powered off after its video had stalled near startup;
another ended on a stale network status. Removing periodic app-registration
messages did not stop the video on this body, so that proposed low-power test was
aborted. A Bluetooth-only test without Wi-Fi sockets lost fresh camera telemetry
after 28 minutes, 23 seconds; an independent C210 image then showed the Pocket's
display and status light off. Its normal Bluetooth keepalive did not keep this
camera available. No low-power keep-awake mode has been qualified.
An initial BLE-only nudge/return check produced no change in the reported gimbal
position, so its planned long idle trial was not started. Gimbal control has been
verified through the Wi-Fi datalink, not through this BLE-only experiment.

Initial Bluetooth credential delivery sometimes
needs a manual new connection. Windows now explicitly renews only the selected
camera adapter's DHCP lease; several subsequent hardware connections succeeded.
Bluetooth requests and replies are spaced by at least 120 ms, following the
[documented GATT pacing requirement](https://opencapture.org/openpocketcine/docs/protocol/ble/).
This avoids bursts; it does not establish that cold-start credential delivery is fixed.
No automatic reconnection masks failures.
