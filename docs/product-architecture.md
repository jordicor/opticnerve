# One engine, two products

[Opticnerve](https://github.com/jordicor/opticnerve) is the shared Python engine.
[Jibwing](https://github.com/jordicor/jibwing-ai-cameraman-for-solo-creators) focuses on filming, with an Android
app and a recording companion profile. [MyCamIsAlive](https://github.com/jordicor/mycamisalive)
focuses on the home: conversation, guardian behavior, games and personality.

Both products are small Python packages that require **Opticnerve 0.3.0 exactly**.
They do not contain copies of the engine. `jibwing start` runs the engine's
`companion` command; `mycamisalive start` runs `live`. All existing engine commands stay
available through either product name, subject to the connected camera's capabilities.
The products provide role instructions and default personas; your saved name/persona
still takes precedence. This is a difference in focus, not paid feature tiers.

## Who owns what

Everything that runs in the Python process is Opticnerve's: cameras, voice, vision,
memory, the companion server and its AI tools, the home pet. Opticnerve never names a
product. A product brings what is its own through its profile (`profile.json`): its
name, persona and AI instructions and, for an app, the AI's guide to that app and the
languages of its screens. An optional `elevenlabs_voice_ids` map supplies default voice IDs by
ElevenLabs language code, such as `en`; user language-specific or shared voice settings take
precedence. A product package imports only `opticnerve.products`; one that
runs in a container asks the engine to start what the container needs
(`opticnerve.container`). A new capability a product needs is built in Opticnerve.

## Version agreement

Each launch checks the product profile's engine version before opening devices or
providers. The wire contract's version is defined by Opticnerve's
`companion/web/contract.json`. Jibwing receives the same file as `protocol.json`
when its release source is prepared. Gradle embeds that version in the APK; the
browser embeds the server's matching version in its served script. Clients and
server reject incompatible versions clearly, without downgrade or legacy shims.
The Android gateway authenticates and checks the server before opening the camera.

Install matching releases of the APK and Python product package. An old pairing file
must be exported again with the matching server. Product and engine patch versions
need not share a number forever; the exact dependency pin and wire version specify
compatibility explicitly.

## Data and providers

The default data home is Opticnerve's shared home. Use `--home PATH` or
`OPTICNERVE_HOME` for a separate installation. Camera/place boundaries and consent
rules remain in the shared engine; recording conversations have their own place.
No product account or hosted SaaS is required. You provide the server and provider
accounts. Selected cloud providers receive the audio, requested images and prompts
needed to perform their work; local-first does not mean entirely offline.
