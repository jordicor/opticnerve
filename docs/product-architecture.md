# One engine, two products

[Opticnerve](https://github.com/jordicor/opticnerve) is the shared Python engine.
[Jibwing](https://github.com/jordicor/jibwing-ai-cameraman-for-solo-creators) focuses on filming, with an Android
app and a recording companion profile. [MyCamIsAlive](https://github.com/jordicor/mycamisalive)
focuses on the home: conversation, guardian behavior, games and personality.

Both products are small Python packages pinned to an exact Opticnerve release.
They do not contain copies of the engine. `jibwing start` runs `companion`;
`mycamisalive start` runs `live`. Other engine commands remain available through
either product name, subject to the connected camera's capabilities.

## Responsibilities

Devices, voice, perception, memory, the companion server and its tools, and home
behavior belong to Opticnerve. The engine does not import product packages.
Product-specific names, personas, instructions, app languages and help articles
come from each product's `profile.json`; comments and regression tests may name products.

A product package imports `opticnerve.products`. The engine also owns container
startup (`opticnerve.container`). Profiles may supply language-specific
`elevenlabs_voice_ids` and a home panel theme; saved user settings take precedence.
See [customization](customizing.md) for the engine's content and configuration.

## Version agreement

The engine version is `opticnerve.__version__`. Each product's package dependency
and profile must name that exact version; launch checks it before opening devices or providers.
Product profile and package versions agree, as does the Android app's `versionName`.

The wire contract is `opticnerve/companion/web/contract.json`. Jibwing receives it as
`protocol.json` in its release source, and Gradle embeds it in the APK. The browser
uses the matching version in the served script. Clients and server reject incompatible
protocols before opening the camera, without downgrade or legacy shims.

A pairing file contains the server URL and token. It remains usable across protocol
updates while those credentials are valid; update the APK and server together, without
re-exporting unchanged credentials. Product and engine version numbers need not match:
the dependency pin and wire contract express their respective compatibility requirements.

## Data and providers

The default data home is Opticnerve's shared home. Use `--home PATH` or
`OPTICNERVE_HOME` for a separate installation. Camera/place boundaries and consent
remain in the engine; recording conversations have their own place.

No product account or hosted SaaS is required. You provide the server and provider
accounts. Selected cloud providers receive the audio, requested images and prompts
needed for their work. MIT covers this project's code; third-party models and
services retain their own terms.
