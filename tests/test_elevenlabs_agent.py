import asyncio
import base64
import dataclasses
import json
import unittest
from unittest.mock import patch

from opticnerve.companion.preferences import VERDICT_TOOL
from opticnerve.companion.remote import RemoteCamera
from opticnerve.companion.server import companion_brains
from opticnerve.companion.tools import CompanionTools
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.realtime import ToolSpec, create_provider
from opticnerve.realtime.elevenlabs import ElevenLabsAgent, agent_llms, client_tool, llm_label, tool_parameters
from opticnerve.spoken_languages import AGENT_LANGUAGES

from .helpers import AsyncTestCase, temp_home

MOVE = ToolSpec(
    "camera_move",
    "Pan or tilt a little.",
    {
        "type": "object",
        "properties": {"direction": {"type": "string", "enum": ["left", "right"]}, "seconds": {"type": "number"}},
        "required": ["direction"],
    },
)


class FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self.text = json.dumps(body)
        self.content = self.text.encode()
        self._body = body

    def json(self):
        return self._body


class FakeApi:
    """The ElevenLabs REST endpoints the adapter uses, recording each call."""

    def __init__(self):
        self.calls = []

    def __call__(self, method, url, **kwargs):
        path = url.removeprefix("https://api.elevenlabs.io/v1")
        self.calls.append((method, path, kwargs.get("json")))
        if (method, path) == ("POST", "/convai/tools"):
            return FakeResponse(200, {"id": f"tool-{len(self.calls)}"})
        if (method, path) == ("POST", "/convai/agents/create"):
            return FakeResponse(200, {"agent_id": "agent-1"})
        if method == "PATCH":
            return FakeResponse(200, {})
        if path == "/convai/conversation/get-signed-url":
            return FakeResponse(200, {"signed_url": "wss://api.elevenlabs.io/v1/convai/conversation?token=x"})
        if path.endswith("/files"):
            return FakeResponse(200, {"file_id": "file-1"})
        return FakeResponse(404, {"detail": "unknown"})


def config_with_key(**changes):
    return dataclasses.replace(Config.load(), elevenlabs_api_key="xi-test-key", **changes)


class SetupTests(unittest.TestCase):
    def test_every_property_gets_the_description_elevenlabs_requires(self):
        schema = tool_parameters(MOVE.parameters)
        self.assertEqual(schema["properties"]["seconds"]["description"], "seconds")
        self.assertEqual(schema["properties"]["direction"]["enum"], ["left", "right"])
        self.assertTrue(client_tool(MOVE)["expects_response"])

    def test_a_tool_schema_with_additional_properties_fails_when_it_is_built(self):
        # ElevenLabs answers HTTP 422 to additionalProperties anywhere in a client tool's parameters.
        object_schema = {"type": "object", "properties": {"query": {"type": "string"}}}
        with self.assertRaisesRegex(ValueError, "additionalProperties"):
            ToolSpec("search", "Search.", {**object_schema, "additionalProperties": False})
        nested = {"type": "object", "properties": {"filter": {**object_schema, "additionalProperties": False}}}
        with self.assertRaisesRegex(ValueError, "additionalProperties"):
            ToolSpec("search", "Search.", nested)

    def test_tracking_box_uses_elevenlabs_array_schema_without_mutating_shared_limits(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        spec = next(tool for tool in CompanionTools(camera, "Mochi").catalog([]) if tool.name == "camera_track")
        original = json.loads(json.dumps(spec.parameters))
        parameters = client_tool(spec)["parameters"]
        box = parameters["properties"]["box"]
        self.assertEqual(set(box), {"type", "items", "description"})
        self.assertEqual(box["items"], {"type": "number", "description": "item"})
        self.assertEqual(box["description"], original["properties"]["box"]["description"])
        self.assertEqual(parameters["required"], ["view_id", "box"])
        self.assertEqual(spec.parameters, original)
        self.assertEqual(original["properties"]["box"]["minItems"], 4)
        self.assertEqual(original["properties"]["box"]["maxItems"], 4)

    def test_object_selection_and_stop_do_not_wait_for_progress_speech(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        configs = {tool.name: client_tool(tool) for tool in CompanionTools(camera, "Mochi").catalog([])}
        for name in ("camera_follow_subject",):
            self.assertEqual(configs[name]["pre_tool_speech"], "force")
            self.assertEqual(configs[name]["execution_mode"], "post_tool_speech")
        for name in ("camera_tracking_view", "camera_track", "camera_confirm_command"):
            self.assertEqual(configs[name]["pre_tool_speech"], "off")
            self.assertNotIn("execution_mode", configs[name])
        for name in ("camera_stop", "camera_stop_tracking"):
            self.assertEqual(configs[name].get("execution_mode", "immediate"), "immediate")
            self.assertNotEqual(configs[name].get("pre_tool_speech"), "force")

    def test_agent_and_tools_are_created_once_and_patched_only_when_changed(self):
        with temp_home():
            config = config_with_key()
            api = FakeApi()
            with patch("requests.request", api):
                agent = ElevenLabsAgent(config, telephone=False)
                self.assertEqual(agent._prepare([MOVE]), "wss://api.elevenlabs.io/v1/convai/conversation?token=x")
                created = [call[:2] for call in api.calls]
                self.assertEqual(created.count(("POST", "/convai/tools")), 1)  # camera_move; skip_turn is built in
                body = next(call[2] for call in api.calls if call[1] == "/convai/agents/create")
                prompt = body["conversation_config"]["agent"]["prompt"]
                self.assertEqual(prompt["llm"], "claude-opus-5-5")
                self.assertEqual(prompt["built_in_tools"]["skip_turn"]["params"], {"system_tool_type": "skip_turn"})
                self.assertEqual(body["conversation_config"]["asr"]["user_input_audio_format"], "pcm_16000")
                self.assertEqual(body["conversation_config"]["agent"]["first_message"], "")
                # Silence does not make the agent ask whether anyone is still there every 7 s.
                self.assertEqual(body["conversation_config"]["turn"], {"turn_timeout": 30})
                conversation = body["conversation_config"]["conversation"]
                self.assertEqual(conversation["max_duration_seconds"], 7200)
                self.assertEqual(
                    conversation["file_input"],
                    {"enabled": True, "max_files_in_memory": 3, "max_files_per_conversation": -1},
                )
                api.calls.clear()
                ElevenLabsAgent(config, telephone=False)._prepare([MOVE])
                self.assertEqual([call[0] for call in api.calls], ["GET"])  # Only a new signed URL.
                api.calls.clear()
                ElevenLabsAgent(config, "claude-sonnet-5-5", telephone=False)._prepare([MOVE])
                # Another LLM gets an agent of its own, so two brains never rewrite one agent in turn.
                self.assertEqual([call[:2] for call in api.calls][0], ("POST", "/convai/agents/create"))
                self.assertEqual(api.calls[0][2]["conversation_config"]["agent"]["prompt"]["llm"], "claude-sonnet-5-5")
                api.calls.clear()
                ElevenLabsAgent(config, "claude-sonnet-5-5", "voice-2", telephone=False)._prepare([MOVE])
                self.assertEqual(api.calls[0][0], "POST")
                self.assertEqual(api.calls[0][2]["conversation_config"]["tts"]["voice_id"], "voice-2")

    def test_fixed_language_voices_and_session_renewal_keep_their_own_selection(self):
        with temp_home():
            config = config_with_key(elevenlabs_voice_ids={"en": "A" * 20, "es": "B" * 20})
            api = FakeApi()
            with patch("requests.request", api):
                for language, expected in (("en", "A" * 20), ("es", "B" * 20), ("de", "")):
                    agent = ElevenLabsAgent(config, language=language)
                    self.assertEqual(agent.voice, expected)
                    self.assertEqual(agent.fresh().voice, expected)
                    api.calls.clear()
                    agent._prepare([MOVE])
                    body = next(call[2] for call in api.calls if call[1] == "/convai/agents/create")
                    self.assertEqual(body["conversation_config"]["tts"].get("voice_id", ""), expected)
                api.calls.clear()
                ElevenLabsAgent(config, language="en")._prepare([MOVE])
                self.assertEqual([call[0] for call in api.calls], ["GET"])
            explicit = create_provider(config, "elevenlabs", voice="C" * 20, language="es")
            self.assertEqual(explicit.fresh().voice, "C" * 20)

    def test_auto_keeps_the_provider_voice_for_languages_without_their_own_id(self):
        with temp_home():
            config = config_with_key(elevenlabs_voice_ids={"en": "A" * 20, "es": "B" * 20})
            agent = ElevenLabsAgent(config, language="auto")
            self.assertEqual(agent.voice, "A" * 20)
            self.assertNotIn(agent.base_language, config.elevenlabs_voice_ids)
            self.assertEqual(agent.fresh().voice_ids, config.elevenlabs_voice_ids)
            api = FakeApi()
            with patch("requests.request", api):
                agent._prepare([])
            body = api.calls[0][2]["conversation_config"]
            self.assertNotIn("voice_id", body["tts"])
            self.assertEqual(body["agent"]["language"], agent.base_language)
            self.assertIn("language_detection", body["agent"]["prompt"]["built_in_tools"])
            for language, voice_id in config.elevenlabs_voice_ids.items():
                self.assertEqual(body["language_presets"][language]["overrides"]["tts"]["voice_id"], voice_id)
            self.assertEqual(body["language_presets"]["de"], {"overrides": {}})

    def test_auto_language_presets_use_own_ids_and_preserve_the_shared_voice(self):
        with temp_home():
            for base, shared in (("es", ""), ("en", "C" * 20)):
                config = config_with_key(language=base, elevenlabs_voice_id=shared, elevenlabs_voice_ids={"en": "A" * 20})
                agent = ElevenLabsAgent(config, language="auto")
                self.assertEqual(agent.fresh().voice_ids, {"en": "A" * 20})
                api = FakeApi()
                with patch("requests.request", api):
                    agent._prepare([])
                body = next(call[2] for call in api.calls if call[1] == "/convai/agents/create")["conversation_config"]
                expected_base = "A" * 20 if base == "en" else ""
                self.assertEqual(body["tts"].get("voice_id", ""), expected_base)
                presets = body["language_presets"]
                if base == "es":
                    self.assertEqual(presets["en"]["overrides"]["tts"]["voice_id"], "A" * 20)
                    self.assertEqual(presets["de"], {"overrides": {}})
                else:
                    self.assertEqual(presets["es"]["overrides"]["tts"]["voice_id"], shared)
                explicit = ElevenLabsAgent(config, voice="D" * 20, language="auto")
                self.assertEqual(explicit.voice_ids, {})
                self.assertEqual(explicit.fresh().voice, "D" * 20)

    def test_language_modes_and_tool_sets_each_keep_their_own_agent(self):
        with temp_home():
            config = config_with_key()
            api = FakeApi()
            with patch("requests.request", api):
                ElevenLabsAgent(config, telephone=False, language="de")._prepare([MOVE])
                fixed = next(call[2] for call in api.calls if call[1] == "/convai/agents/create")
                agent = fixed["conversation_config"]["agent"]
                # It starts in the configured language; each conversation sets its own.
                self.assertEqual(agent["language"], "en")
                self.assertNotIn("language_detection", agent["prompt"]["built_in_tools"])
                self.assertNotIn("language_presets", fixed["conversation_config"])
                overrides = fixed["platform_settings"]["overrides"]["conversation_config_override"]["agent"]
                self.assertEqual(overrides, {"prompt": {"prompt": True}, "language": True})
                api.calls.clear()
                ElevenLabsAgent(config, telephone=False, language="auto")._prepare([MOVE])
                follows = next(call[2] for call in api.calls if call[1] == "/convai/agents/create")
                tools = follows["conversation_config"]["agent"]["prompt"]["built_in_tools"]
                self.assertEqual(tools["language_detection"]["params"], {"system_tool_type": "language_detection"})
                presets = follows["conversation_config"]["language_presets"]
                self.assertEqual(set(presets), set(AGENT_LANGUAGES) - {"en"})
                self.assertNotIn("zh", presets)
                api.calls.clear()
                # Another tool set (the custom instructions review) is another agent, not a rewrite of this one.
                ElevenLabsAgent(config, telephone=False, language="de")._prepare([VERDICT_TOOL])
                self.assertIn(("POST", "/convai/agents/create"), [call[:2] for call in api.calls])
                self.assertNotIn("PATCH", [call[0] for call in api.calls])
                api.calls.clear()
                ElevenLabsAgent(config, telephone=False, language="fr")._prepare([MOVE])
                self.assertEqual([call[0] for call in api.calls], ["GET"])  # The fixed agent serves every language.
            with self.assertRaisesRegex(ConfigError, "agent language"):
                ElevenLabsAgent(config, telephone=False, language="xx")

    def test_each_camera_keeps_its_own_tools_and_agent(self):
        with temp_home():
            api = FakeApi()
            with patch("requests.request", api):
                ElevenLabsAgent(config_with_key(), telephone=False)._prepare([MOVE])
                api.calls.clear()
                # Another camera describes its head (or its places) its own way: a tool and an agent of its own.
                office = dataclasses.replace(MOVE, description="Pan or tilt the office camera a tiny bit.")
                ElevenLabsAgent(config_with_key(camera_profile="office"), telephone=False)._prepare([office])
                self.assertEqual(
                    [call[:2] for call in api.calls][:2], [("POST", "/convai/tools"), ("POST", "/convai/agents/create")]
                )
                self.assertNotIn("PATCH", [call[0] for call in api.calls])
                api.calls.clear()
                ElevenLabsAgent(config_with_key(), telephone=False)._prepare([MOVE])
                self.assertEqual([call[0] for call in api.calls], ["GET"])

    def test_the_pin_waits_for_no_word_and_slow_home_tools_get_time(self):
        self.assertEqual(client_tool(dataclasses.replace(MOVE, name="verify_pin"))["pre_tool_speech"], "off")
        for name in ("find_person", "look_at", "look_at_place", "look_everywhere"):
            self.assertEqual(client_tool(dataclasses.replace(MOVE, name=name))["response_timeout_secs"], 120)

    def test_a_tool_deleted_in_the_dashboard_fails_with_the_store_to_remove(self):
        with temp_home():
            config = config_with_key()
            api = FakeApi()
            with patch("requests.request", api):
                ElevenLabsAgent(config, telephone=False)._prepare([MOVE])
                changed = dataclasses.replace(MOVE, description="Pan or tilt a tiny bit.")

                def gone(method, url, **kwargs):
                    return FakeResponse(404, {"detail": "not found"}) if method == "PATCH" else api(method, url, **kwargs)

                with patch("requests.request", gone):
                    with self.assertRaisesRegex(ConfigError, "elevenlabs-agents.json"):
                        ElevenLabsAgent(config, telephone=False)._prepare([changed])

    def test_provider_needs_its_key_and_is_offered_with_claude_first(self):
        with temp_home():
            with self.assertRaisesRegex(ConfigError, "ELEVENLABS_API_KEY"):
                create_provider(dataclasses.replace(Config.load(), elevenlabs_api_key=""), "elevenlabs", telephone=False)
            provider = create_provider(config_with_key(), "elevenlabs", vision="on-demand", telephone=False)
            self.assertEqual((provider.model, provider.input_rate, provider.output_rate), ("claude-opus-5-5", 16000, 16000))
            llms = [{"llm": "claude-opus-5-5", "vision": True}, {"llm": "glm-52", "vision": False}]
            keys = {"gemini_api_key": "g-test", "openai_api_key": "o-test"}
            brains = companion_brains(config_with_key(realtime_provider="gemini", realtime_model="", **keys), llms)
            # The phone shows a family, then for an agent its maker and model.
            self.assertEqual(
                [(brain["family"], brain["vendor"], brain["choice"], brain["vision"]) for brain in brains],
                [
                    ("Gemini Live", "", "Gemini 4 Live (fast turns)", True),
                    ("Gemini Live", "", "Gemini Live 1 (70+ languages)", True),
                    ("Gemini Live", "", "Gemini Live Duplex 1 (continuous, best in English)", True),
                    ("OpenAI Live", "", "GPT-Live 1.2 (full-duplex)", True),
                    ("OpenAI Live", "", "GPT-Live 1.1 (full-duplex)", True),
                    ("ElevenLabs Agent", "Claude", "Opus 5.5", True),
                    ("ElevenLabs Agent", "GLM", "GLM 52", False),
                ],
            )
            self.assertEqual(brains[2]["id"], "gemini:gemini-live-duplex-1")
            self.assertEqual(brains[3]["id"], "openai-live:gpt-live-1.2")
            self.assertEqual(brains[4]["id"], "openai-live:gpt-live-1.1")
            self.assertEqual(brains[5]["id"], "elevenlabs:claude-opus-5-5")
            self.assertEqual(brains[5]["label"], "Claude Opus 5.5")
            only = companion_brains(dataclasses.replace(Config.load(), elevenlabs_api_key="", realtime_provider="xai"), [])
            self.assertEqual([(brain["provider"], brain["vision"]) for brain in only], [("xai", False)])
            # A model asked for on the command line is offered even when ElevenLabs no longer lists it.
            asked = companion_brains(config_with_key(realtime_provider="elevenlabs", realtime_model="claude-opus-4-1"), llms)
            self.assertEqual([brain["model"] for brain in asked], ["claude-opus-4-1", "claude-opus-5-5", "glm-52"])

    def test_the_agent_llms_are_the_current_ones_with_tools_newest_first(self):
        listed = [
            {"llm": "gpt-4o", "supports_image_input": True, "supports_parallel_tool_calls": True,
             "deprecation_info": {"is_deprecated": True}},
            {"llm": "claude-haiku-5-5", "supports_image_input": True, "supports_parallel_tool_calls": True},
            {"llm": "claude-opus-5", "supports_image_input": True, "supports_parallel_tool_calls": True},
            {"llm": "claude-opus-5-5", "supports_image_input": True, "supports_parallel_tool_calls": True},
            {"llm": "claude-haiku-4-5@20251001", "is_checkpoint": True, "supports_parallel_tool_calls": True},
            {"llm": "custom-llm", "supports_parallel_tool_calls": True},
            {"llm": "qwen3-4b", "supports_parallel_tool_calls": False},
            {"llm": "glm-52", "supports_image_input": False, "supports_parallel_tool_calls": True},
            {"llm": "gpt-6.2-sol", "supports_image_input": True, "supports_parallel_tool_calls": True},
        ]  # fmt: skip
        with temp_home():
            with patch("requests.get", return_value=FakeResponse(200, {"llms": listed})) as get:
                llms = agent_llms(config_with_key())
            self.assertTrue(get.call_args.args[0].endswith("/convai/llm/list"))
            self.assertEqual(
                [(llm["llm"], llm["vision"]) for llm in llms],
                [
                    ("claude-opus-5-5", True),
                    ("claude-haiku-5-5", True),
                    ("claude-opus-5", True),
                    ("gpt-6.2-sol", True),
                    ("glm-52", False),
                ],
            )
            with patch("requests.get", return_value=FakeResponse(401, {"detail": "xi-test-key is invalid"})):
                with self.assertRaises(RuntimeError) as failed:
                    agent_llms(config_with_key())
            self.assertNotIn("xi-test-key", str(failed.exception))
        self.assertEqual(
            [llm_label(llm, False) for llm in ("claude-sonnet-4-6", "gpt-5.4-mini", "gemini-3.1-pro-preview", "qwen36-35b-a3b")],
            ["Sonnet 4.6", "GPT 5.4 Mini", "Gemini 3.1 Pro Preview", "Qwen36 35B A3B"],
        )


class ConversationTests(AsyncTestCase):
    """The WebSocket protocol against a local stand-in for ElevenLabs."""

    async def asyncSetUp(self):
        from websockets.asyncio.server import serve

        self.enterContext(temp_home())
        self.received = []
        self.outgoing: asyncio.Queue = asyncio.Queue()

        async def handler(websocket):
            async def reader():
                async for raw in websocket:
                    self.received.append(json.loads(raw))

            task = asyncio.create_task(reader())
            try:
                while True:
                    message = await self.outgoing.get()
                    if message is None:
                        break
                    await websocket.send(json.dumps(message))
            finally:
                task.cancel()

        self.server = await serve(handler, "127.0.0.1", 0)
        url = f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}/conversation"
        self.agent = ElevenLabsAgent(config_with_key(), telephone=False)
        self.agent._prepare = lambda tools: url
        self.agent._store = type("Store", (), {"upload": lambda self, conversation, jpeg: "file-9"})()

    async def asyncTearDown(self):
        await self.outgoing.put(None)
        self.server.close()
        await self.server.wait_closed()

    async def wait_for(self, predicate):
        async with asyncio.timeout(2):
            while not predicate():
                await asyncio.sleep(0.01)

    async def test_an_agent_that_follows_the_speaker_sets_no_language(self):
        self.agent.language = "auto"
        await self.outgoing.put(
            {
                "type": "conversation_initiation_metadata",
                "conversation_initiation_metadata_event": {
                    "conversation_id": "conv-2",
                    "user_input_audio_format": "pcm_16000",
                    "agent_output_audio_format": "pcm_16000",
                },
            }
        )
        await self.agent.connect("Be Mochi.", [MOVE])
        await self.wait_for(lambda: self.received)
        # With no language-specific voices the agent's base is already the configured starting language.
        self.assertNotIn("language", self.received[0]["conversation_config_override"]["agent"])

    async def test_auto_selects_the_initial_voice_preset_and_keeps_it_after_renewal(self):
        agent = ElevenLabsAgent(config_with_key(elevenlabs_voice_ids={"en": "A" * 20}), telephone=False, language="auto")
        agent = agent.fresh()
        agent._prepare = self.agent._prepare
        self.assertNotEqual(agent.base_language, "en")
        await self.outgoing.put(
            {
                "type": "conversation_initiation_metadata",
                "conversation_initiation_metadata_event": {
                    "conversation_id": "conv-language",
                    "user_input_audio_format": "pcm_16000",
                    "agent_output_audio_format": "pcm_16000",
                },
            }
        )
        await agent.connect("Speak the person's language.", [MOVE])
        await self.wait_for(lambda: self.received)
        self.assertEqual(self.received[0]["conversation_config_override"]["agent"]["language"], "en")
        await agent.close()

    async def test_conversation_events_tools_interruptions_and_pictures(self):
        await self.outgoing.put(
            {
                "type": "conversation_initiation_metadata",
                "conversation_initiation_metadata_event": {
                    "conversation_id": "conv-1",
                    "user_input_audio_format": "pcm_16000",
                    "agent_output_audio_format": "pcm_16000",
                },
            }
        )
        await self.agent.connect("Be Mochi.", [MOVE])
        await self.wait_for(lambda: self.received)
        self.assertEqual(self.received[0]["conversation_config_override"]["agent"]["prompt"]["prompt"], "Be Mochi.")
        # A fixed language goes with each conversation (this adapter's is the configured one).
        self.assertEqual(self.received[0]["conversation_config_override"]["agent"]["language"], "en")
        self.assertEqual(self.agent.conversation_id, "conv-1")
        await self.agent.send_context("The phone's default speaker changed.")
        await self.wait_for(lambda: any(message.get("type") == "contextual_update" for message in self.received))
        self.assertFalse(any(message.get("type") == "user_message" for message in self.received))
        events = self.agent.events()

        await self.agent.send_audio(b"\x01\x00" * 160, 16000)
        await self.wait_for(lambda: any("user_audio_chunk" in message for message in self.received))
        for message in (
            {"type": "ping", "ping_event": {"event_id": 7}},
            {"type": "user_transcript", "user_transcription_event": {"user_transcript": "Mochi, look left", "event_id": 1}},
            {"type": "audio", "audio_event": {"audio_base_64": base64.b64encode(b"\x02\x00" * 80).decode(), "event_id": 2}},
            {"type": "client_tool_call", "client_tool_call": {"tool_name": "camera_move", "tool_call_id": "c1",
                                                              "parameters": {"direction": "left"}}},
            {"type": "interruption", "interruption_event": {"event_id": 3}},
            {"type": "audio", "audio_event": {"audio_base_64": base64.b64encode(b"\x03\x00").decode(), "event_id": 2}},
            {"type": "audio", "audio_event": {"audio_base_64": base64.b64encode(b"\x04\x00").decode(), "event_id": 3}},
            {"type": "agent_response", "agent_response_event": {"agent_response": "Done.", "event_id": 3}},
        ):  # fmt: skip
            await self.outgoing.put(message)
        seen = []
        async with asyncio.timeout(2):
            async for event in events:
                seen.append(event)
                if event.kind == "turn_complete":
                    break
        kinds = [(event.kind, event.turn) for event in seen]
        self.assertEqual(kinds[0], ("transcript", ""))
        first_reply = kinds[1][1]
        self.assertEqual(kinds[1:4], [("audio", first_reply), ("tool_call", first_reply), ("interrupted", first_reply)])
        # Audio carries the user turn it answers: the cut reply's leftover (turn 2) is dropped, the answer to the
        # interrupting turn 3 plays as a new reply.
        self.assertEqual([event.pcm for event in seen if event.kind == "audio"], [b"\x02\x00" * 80, b"\x04\x00"])
        self.assertNotEqual(seen[4].turn, first_reply)
        await self.wait_for(lambda: {"type": "pong", "event_id": 7} in self.received)

        # A picture taken for a tool follows that tool's result.
        await self.agent.send_image(b"\xff\xd8jpeg\xff\xd9")
        self.assertFalse([message for message in self.received if message.get("type") == "multimodal_message"])
        await self.agent.send_tool_result("c1", "camera_move", {"ok": True}, silent=False)
        await self.wait_for(lambda: any(message.get("type") == "multimodal_message" for message in self.received))
        kinds = [message.get("type") for message in self.received]
        self.assertLess(kinds.index("client_tool_result"), kinds.index("multimodal_message"))
        result = next(message for message in self.received if message.get("type") == "client_tool_result")
        self.assertEqual((result["tool_call_id"], json.loads(result["result"]), result["is_error"]), ("c1", {"ok": True}, False))
        multimodal = next(message for message in self.received if message.get("type") == "multimodal_message")
        self.assertEqual(multimodal["files"], [{"type": "file_input", "file_id": "file-9"}])
        await self.agent.close()

    async def test_wrong_audio_format_is_refused(self):
        await self.outgoing.put(
            {
                "type": "conversation_initiation_metadata",
                "conversation_initiation_metadata_event": {
                    "conversation_id": "conv-2",
                    "user_input_audio_format": "pcm_16000",
                    "agent_output_audio_format": "pcm_44100",
                },
            }
        )
        with self.assertRaisesRegex(RuntimeError, "pcm_16000 both ways"):
            await self.agent.connect("Be Mochi.", [MOVE])
        await self.agent.close()


if __name__ == "__main__":
    unittest.main()
