# Security

Opticnerve runs on your computer or server and controls your camera. Jibwing can
connect a camera through your Android phone; MyCamIsAlive usually runs on the home LAN.

## Threat model in one paragraph

Camera protocols and local support services belong on your LAN (or a VPN you control). The camera's RTSP
and ONVIF services, go2rtc, the optional STT server and Ollama have little or no
authentication of their own, so anyone who can reach them can watch the camera,
move it or speak through it. The bridge binds go2rtc and the STT server to
`127.0.0.1` by default; only change that (`OPTICNERVE_GO2RTC_LAN=true`,
`stt-server --host 0.0.0.0`) on a network you trust. **Never forward these ports
to the internet.**

Jibwing's authenticated companion endpoint is different: the phone can reach it
through a trusted HTTPS/WSS reverse proxy or direct TLS. Expose only that endpoint,
keep its pairing token private, and do not forward the camera/relay/STT ports along
with it. Chosen AI providers receive the audio, images and prompts needed for their
work, under your account.

### go2rtc

`go2rtc start` runs go2rtc with a config the bridge writes:

- **The file holds no password.** It names each one as `${NAME}`, and go2rtc gets
  the values in its environment from the bridge. It does not get the API keys and
  other secrets the bridge loaded.
- **Its API asks for a password, also from this computer.** The bridge makes a
  random one, keeps it in `runtime/go2rtc.api-password` of the bridge home and
  sends it with every call. A web page open in your browser can reach a loopback
  port, and without this it could make the camera speaker play something.
  go2rtc's own viewer at `http://127.0.0.1:1984` asks for the same pair (user
  `bridge`).
- **Its API is limited** to what the bridge and that viewer use (`/`, `/api`,
  `/api/streams`, `/api/ws`): the config cannot be read or replaced through it,
  go2rtc cannot be restarted or stopped through it, and `exec` sources may only
  run ffmpeg.
- **Its RTSP restream (port 8554) has no password.** Any program or user of this
  computer can watch the camera through it, and feed the voice stream that an
  open realtime conversation plays on the speaker; with `OPTICNERVE_GO2RTC_LAN=true`,
  so can your network.

The STT server refuses uploads over 25 MB before reading them and transcribes
one at a time; it has no authentication.

## Secrets

The bridge keeps the Camera Account password, the TP-Link account password and
the API keys in one of two stores, chosen by `OPTICNERVE_SECRET_STORE`
(`opticnerve setup` asks; `opticnerve secrets show` says where each one
is, never its value):

- **`file`** (default): the `.env` of your bridge home (`opticnerve doctor`
  shows where), outside the source tree, and a `password_file` per camera
  profile. Plain text. On Linux and macOS the bridge writes these files with
  mode `0600`; on Windows they are protected by your user profile.
- **`keyring`** (extra `keyring`): the operating system's own store, tied to
  your user on this computer: Windows Credential Manager, the macOS Keychain, or
  the Secret Service / KWallet of a Linux desktop. Camera/provider secrets then stay out of `.env`. Other runtime credentials,
  including the phone pairing token, can still be files in the data home: protect
  that directory and its backups too. It does **not**
  protect against a program that runs as you: that program can ask the keyring
  too. A machine without such a store (a headless Linux box) uses `file`; the
  bridge never falls back from one store to the other on its own.

`opticnerve secrets move --to keyring` (or `--to file`) moves everything
and removes it from the other store. A password written inside `cameras.json`
is refused.

Also:

- On Linux and macOS everything the bridge creates is private to your user
  (umask `077`): the house diary, conversations, captures and logs too.
  `doctor` warns when other users can read the bridge home.
- The TP-Link account password is only needed for the camera speaker (Tapo's
  two-way audio protocol) and for optional native features. It is used locally
  by go2rtc / pytapo and never sent anywhere else by this project. It is the
  password of your whole TP-Link account: give that account one it shares with
  nothing else.
- Error messages (also the `--debug` traceback) mask URL credentials, API-key
  query parameters, Aurvek tokens and every secret the bridge has configured.
  If you find a leak, please report it.
- **Known gap:** ffmpeg receives the camera's RTSP URL, with the Camera Account
  password, on its command line, so other users of the same computer can see it
  in the process list. Use a dedicated Camera Account. The camera itself speaks
  RTSP and ONVIF without encryption, so its video and sound cross your local
  network unprotected.

## Prompt injection is physical here

Speech heard by the camera (a person, the TV, a radio) and text visible to it
(a sign held up to the lens) reach the language model, which can move the camera
and speak. The bridge limits what models can do (closed lists of gestures,
emotions and sounds, short move durations, a cap on tool calls per turn, no
shell access), but treat any brain as untrusted input to a device in your home.

## Third-party services

Cloud backends receive audio and images from your home: ElevenLabs (voice,
music, STT), OpenAI and Deepgram (STT), Google Gemini / OpenAI / xAI (realtime
voice), and Aurvek if you host it elsewhere. Local options exist for each
(babble sounds, `stt-server`, Ollama). Free tiers may use your data to improve
products; check each provider's terms.

## Reporting a vulnerability

Please open a private security advisory on GitHub ("Security" tab → "Report a
vulnerability") instead of a public issue. Include steps to reproduce and the
output of `opticnerve doctor --json` with any personal data removed.
