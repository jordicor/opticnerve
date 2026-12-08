# The home panel

A web page on the local network where the people of a place see and steer their pet: what it is doing now,
its modes and weekly routine, the day at home, games, the family and the settings. `live --panel` serves
it from the computer that runs the pet; a phone, tablet or laptop on the same network opens it.

It is never reachable from the Internet: it answers only addresses of the local network, and nothing here
asks a router to forward it.

## Pairing a device

Each phone, tablet or laptop is paired once and belongs to one person: the owner, or a member of the place.
The first device is paired from the computer:

```bash
opticnerve panel pair            # asks whose device it is, then shows a QR code and an address
```

Later devices are paired from the owner's panel (Settings, Devices). The panel makes its own HTTPS
certificate, so the first visit from each device warns that the connection is not private: the address
is the one shown when pairing; continue to it. The owner can revoke a device at any time.

## How the page talks to the engine

For whoever changes the page (`opticnerve/panel/web/`) or the server (`opticnerve/panel/server.py`).

The page is static files served from `opticnerve/panel/web/`. Everything it shows comes from the API below,
over the same HTTPS origin. A paired device keeps its token in that origin's `localStorage` and sends it as
`Authorization: Bearer TOKEN` (never a cookie: browsers send a host's cookies to its other ports too); every
API request also sends the header `X-Panel: 1`.

The server checks the HTTPS origin against the local Host. For a same-origin GET where the browser
omits Origin, it accepts the browser's `Sec-Fetch-Site: same-origin`. Fetch the picture, clips and QR
with the same headers as other API calls, then display or play the resulting blob.

- `GET /api/brand`: no pairing needed. `{"product": str, "theme": {"accent", "accent_ink"} or null,
  "languages": ["es", "en"]}`.
- `POST /api/pair` `{"code": str}`: pairs this browser with a code from `panel pair` or from the owner's
  panel and returns `{"result": me, "token": str}`. An invalid or expired code returns
  `not_paired`; five failed attempts from one client in ten minutes return `busy` on further attempts.
- `POST /api/call/<method>` with a JSON object of parameters: `200 {"result": ...}`, or an error
  `{"error": {"code": str, "message": str, ...}}` with the status below.
- `GET /api/frame?camera=NAME`: the latest picture, `image/jpeg`, never cached.
- `GET /api/clip?id=ID`: a kept sound clip (owner).
- `POST /api/transcribe`: the body is speech recorded in the browser (`audio/webm`, `audio/ogg`,
  `audio/mp4` or `audio/wav`, at most 2 MB): `{"result": {"text": str}}`.
- `GET /api/qr?code=CODE`: the QR of a pairing code the owner just made, `image/svg+xml`.

Error codes: `not_paired` 401 (show how to pair), `pin_required` 403 (ask the owner's PIN, call
`pin_unlock`, then repeat the call), `pin_wrong` 403 (with `tries_left`), `pin_locked` 423,
`not_allowed` 403, `not_found` 404, `invalid` 400, `busy` 409, `unavailable` 503.

### Methods

Who may call them: everyone paired to the place (all), the owner only (owner), and with the owner's PIN
when one is set (PIN). The engine's methods are documented in `opticnerve/panel/control.py`; the
server's own are below.

| Method | Who | Parameters | Result |
| --- | --- | --- | --- |
| `me` | all | | `{"viewer": {"person_id", "name", "role"}, "place", "pet_name", "language", "pin": {"set": bool, "unlocked_until": time or null}}` |
| `pin_unlock` | owner | `pin` | `{"unlocked_until": time}`: PIN methods work until then (5 minutes) |
| `set_pin` | owner, PIN | `pin` | `me`: the owner's new PIN, 4 to 8 digits (with one set, the current one unlocks the change); this device stays unlocked with it |
| `state` | all | | `PanelControl.state` |
| `set_mode` | all | `mode`, `until` | `PanelControl.set_mode` |
| `routine`, `set_routine`, `set_away` | owner | `routine` / `until` | `PanelControl` |
| `spots`, `move`, `go_to_spot` | all | `camera`, `pan`, `tilt` / `spot` | `PanelControl` |
| `save_spot`, `delete_spot` | owner | `camera`, `name` / `spot` | `PanelControl` |
| `chat` | all | `text` | `PanelControl.chat` |
| `day`, `days` | all | `day` | `PanelControl.day` / `days` |
| `games`, `start_game`, `game`, `stop_game` | all | `game`, `options` | `PanelControl` |
| `start_enrollment`, `enrollment` | owner | `name`, `role`, `camera` / `job` | `PanelControl` |
| `people` | all | | `[{"id", "name", "role", "me": bool, "switches": {"recognize", "remember", "follow"}, "face": bool, "devices": int}]`: a member sees only themself |
| `set_switches` | self or owner | `person_id`, `switches` | the person, as in `people` |
| `facts` | self or owner | `person_id` | `[{"id", "text", "when"}]`: what the pet keeps about that person |
| `forget_fact` | self or owner | `person_id`, `fact_id` | `null` |
| `delete_person` | owner, PIN | `person_id` | `null`: their face, voice, memories and devices |
| `settings` | owner | | `{"pet_name", "persona", "personas": [str], "language", "volume": 5..100, "babble": bool, "quiet_hours": "HH:MM-HH:MM" or null, "privacy": {"panorama", "keep_sounds", "share_images"}, "cameras": [{"name", "profile": str or null, "room", "model"}], "brains": {"mind": str or null, "voice": str, "voice_name": str or null}, "choices": {"mind": [str], "voice": [str]}, "alerts": {"chat": str or null, "kinds": {"stranger", "noise", "light"}: bool, "last_error": str or null}, "secrets": [{"name", "label", "set": bool}]}`: `brains.mind` is the inner mind `live` starts with (null: none), `voice` the voice provider and `voice_name` its voice (null: the provider's default); `alerts.chat` is the Telegram chat that gets the alerts (null: none linked) |
| `update_settings` | owner (PIN for `privacy`) | `changes` (any keys of `settings` but `personas`, `cameras`' names and models, `choices`, `alerts.chat`, `alerts.last_error`, `secrets`) | `settings` plus `"restart": bool` when a change applies after restarting the pet (`brains` does) |
| `set_secret` | owner, PIN | `name`, `value` | `null`: write only, never read back |
| `devices` | owner | | `[{"id", "person", "label", "paired_at", "last_seen", "this": bool}]` |
| `add_device` | owner, PIN | `person_id`, `label` | `{"code", "url", "qr", "expires_at"}` (10 minutes, one use) |
| `revoke_device` | owner | `device_id` | `null` |
| `check` | owner | | `{"checks": [{"id", "status": "ok" or "warn" or "fail", "message", "fix"}]}`: the doctor, with the camera |
| `discover_cameras` | owner | | `[{"host", "name", "model": "C210" or "C200" or null, "added": bool}]`: ONVIF cameras that answer on the local network (takes a few seconds) |
| `add_camera` | owner, PIN | `host`, `user`, `password`, `model`, `room` | the camera as in `settings`' `cameras`, plus `"restart": true`: saved for this place once it answered with these details (`invalid` with the reason otherwise); the password goes to the secret store |
| `advanced` | owner | | `{"audio": {"mic_gain_db": -20..30, "processing": str, "processing_modes": [str]}, "hearing": {"backend": str, "backends": [{"id", "ready": bool, "problem": str or null}]}, "models": [{"name", "purpose", "size_mb", "license", "state": "installed" or "missing" or "downloading" or "failed", "progress": 0..1 or null, "error": str or null}], "relay": {"installed": bool, "running": bool, "version": str or null}}` |
| `update_advanced` | owner | `changes`: `{"audio": {"mic_gain_db", "processing"}, "hearing": {"backend"}}`, any of them | `advanced` plus `"restart": bool` |
| `fetch_model` | owner | `name` | `advanced`: the download goes on by itself; call `advanced` again to follow it |
| `relay` | owner | `action`: `"start"` | `advanced`: starts the local audio relay (go2rtc) |
| `link_alerts` | owner, PIN | | `{"code": str, "bot": str}`: from the phone that should get the alerts, send `/start CODE` to the Telegram bot `@BOT` (its token is the secret `TELEGRAM_BOT_TOKEN`), then call `finish_alerts_link`; the code lasts 10 minutes |
| `finish_alerts_link` | owner | | `settings`' `alerts`: the chat that sent the code now gets the alerts, and a first message (`not_found` while no chat sent it) |
| `test_alert` | owner | | `null`: a short test message to the linked chat (`unavailable` without one) |

Alerts are short texts in the place's language, never pictures: someone the pet does not know in view, a loud
noise, a light coming on. They are sent only while the place is in Guardian (away included), and each kind at most
once every few minutes. They are off until the owner links a chat: only that text leaves the computer, through
Telegram.
