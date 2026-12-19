"""Phone audio and Pocket camera sessions, with a local or Android camera link."""

from __future__ import annotations

import asyncio
import dataclasses
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from ..config import REALTIME_PROVIDERS, Config
from ..errors import ConfigError
from ..proc import print_json
from .common import command


def cmd_discover(args):
    from ..companion.bluetooth import discover

    print_json(asyncio.run(discover()))


def camera_factory(config, args):
    from ..body import body_lease
    from ..companion.remote import RemoteCamera

    @asynccontextmanager
    async def connect(peer, role):
        if args.gateway:
            if role != "gateway":
                raise ConfigError("This server requires the Android camera gateway")
            capabilities = peer.camera_capabilities
            camera = RemoteCamera(
                peer,
                can_record=capabilities["can_record"],
                can_track=capabilities["can_track"],
                can_settings=capabilities["can_settings"],
            )
            await asyncio.to_thread(camera.status)
            yield camera
            # The phone owns recording and neutralizes/closes the camera when this socket closes.
            return
        if role != "browser":
            raise ConfigError("This server uses a local Pocket; connect with the browser audio client")
        from ..companion.wifi import PocketWifi

        async with AsyncExitStack() as stack:
            stack.enter_context(body_lease(config, speaker=False))
            ble = None
            if args.ble_address:
                from ..companion.bluetooth import PocketBluetooth
                from ..companion.windows_wifi import join_camera_wifi

                ble = await stack.enter_async_context(PocketBluetooth(args.ble_address))
                await asyncio.to_thread(join_camera_wifi, ble.ssid, ble.password, args.wifi_interface)
                ble.check()
            camera = PocketWifi(args.wifi_host or "192.168.2.1", check_link=ble.check if ble else None)
            # An open in a worker must finish before cancellation releases its sockets.
            opening = asyncio.create_task(asyncio.to_thread(camera.__enter__))
            try:
                await asyncio.shield(opening)
                yield camera
            finally:
                await asyncio.gather(opening, return_exceptions=True)
                await asyncio.to_thread(camera.close)

    return connect


def cmd_companion(config: Config, args):
    from .. import paths
    from ..brains.chatgpt import plan_signed_in, web_answer
    from ..companion.server import CompanionServer, export_pairing, pairing_token, server_tls

    if not 1 <= args.port <= 65535:
        raise ConfigError("Companion port must be within 1..65535")
    if args.listening_cpu_threads is not None:
        profile = config.whisper_profile
        if args.listening_cpu_threads < 1:
            raise ConfigError("--listening-cpu-threads needs a positive number of threads")
        if config.stt_backend != "local-whisper" or profile is None or profile.device != "cpu":
            raise ConfigError("--listening-cpu-threads requires in-process Whisper on CPU. Check setup --hearing.")
        config = dataclasses.replace(config, whisper_profile=dataclasses.replace(profile, cpu_threads=args.listening_cpu_threads))
    tls = server_tls(args.host, args.tls_cert, args.tls_key)
    token_path = Path(args.token_file) if args.token_file else paths.runtime_dir() / "companion.token"
    token = pairing_token(token_path)
    if bool(args.pairing_file) != bool(args.public_url):
        raise ConfigError("Provide --pairing-file and --public-url together")
    if args.pairing_file:
        export_pairing(Path(args.pairing_file), args.public_url, token)
        print(f"Private pairing file: {args.pairing_file}. Transfer it privately and import it in the Android app.")
    provider = args.provider or config.realtime_provider
    # The configured model, voice and transport belong to the configured provider; another one starts from its own.
    configured = provider == config.realtime_provider
    # Outdoor conversations must not inherit the house map or the house's conversation history.
    config = dataclasses.replace(
        config,
        place="companion",
        room="outdoors",
        camera_profile="companion-pocket",
        reachable=False,
        realtime_provider=provider,
        realtime_model=args.model or (config.realtime_model if configured else ""),
        realtime_voice=args.voice or (config.realtime_voice if configured else ""),
        realtime_transport=config.realtime_transport if configured else "websocket",
        realtime_speech_eagerness=config.realtime_speech_eagerness if configured else "",
    )
    # Brains without a search of their own (ElevenLabs agents, OpenAI Realtime) search through the owner's ChatGPT plan.
    web_search = web_answer if plan_signed_in() else None
    server = CompanionServer(
        config,
        token,
        camera_factory(config, args),
        web_search=web_search,
        max_minutes=args.max_minutes,
        idle_timeout=args.idle_timeout,
    )
    server.check()
    print("Voice brains: " + ", ".join(f"{brain['label']} ({brain['detail']})" for brain in server.brains))
    print(
        "Web search: brains without a search of their own use your ChatGPT plan."
        if web_search
        else "Web search: brains without a search of their own have none; sign in a ChatGPT plan with 'chatgpt login'."
    )
    print(f"Companion token file: {token_path}. Enter it in your local client; never paste it in chat.")
    print("The camera opens after authentication. Start conversation enables name detection; calling the name opens paid voice.")
    asyncio.run(server.serve(args.host, args.port, tls))


def register(sub):
    command(
        sub, "companion-discover", "List nearby Pocket 3 Bluetooth identifiers without pairing.", cmd_discover, needs_config=False
    )
    parser = command(sub, "companion", "Run a conversational Pocket companion with phone/headset audio.", cmd_companion)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gateway", action="store_true", help="Receive the camera through the Android cellular gateway.")
    mode.add_argument("--ble-address", help="Pair a local Pocket, wake its Wi-Fi, and join it on Windows.")
    mode.add_argument("--wifi-host", help="Use an already connected Pocket Wi-Fi link, usually 192.168.2.1.")
    parser.add_argument("--wifi-interface", default="", help="Windows Wi-Fi adapter description, if several exist.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tls-cert", help="TLS certificate file. Required outside localhost.")
    parser.add_argument("--tls-key", help="TLS private key file.")
    parser.add_argument("--token-file", help="Private pairing token file; generated if missing.")
    parser.add_argument("--pairing-file", help="Write a private JSON file that the Android app can import.")
    parser.add_argument("--public-url", help="Trusted wss://server/session endpoint for --pairing-file.")
    parser.add_argument(
        "--provider",
        choices=REALTIME_PROVIDERS,
        help="Default voice brain. With ELEVENLABS_API_KEY the phone can also pick ElevenLabs agents with Claude.",
    )
    parser.add_argument("--model", help="Provider model; for elevenlabs, the agent's LLM (default claude-opus-5-5).")
    parser.add_argument(
        "--voice",
        help="Provider voice; for elevenlabs, one voice ID for all languages (otherwise use language-specific defaults).",
    )
    parser.add_argument("--max-minutes", type=float, default=10)
    parser.add_argument("--idle-timeout", type=float, default=90)
    parser.add_argument(
        "--listening-cpu-threads",
        type=int,
        metavar="N",
        help="Limit CPU threads for local Whisper name recognition. Try 1 or 2 to leave CPU available for other work.",
    )
