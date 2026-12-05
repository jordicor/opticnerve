from __future__ import annotations

import hashlib
import json
import os
import time
import unittest
from base64 import urlsafe_b64encode
from unittest.mock import MagicMock, patch
from uuid import UUID

from opticnerve.brains import chatgpt
from opticnerve.brains import chatgpt_auth as auth
from opticnerve.cli import main
from opticnerve.errors import ConfigError

from .helpers import temp_home


class ChatGPTAccountsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home())
        try:
            self.jwt = auth.dependencies()[0]
        except ConfigError as exc:
            self.skipTest(str(exc))

    def test_registration_reuses_host_and_verifies_signed_identity_and_plan(self):
        from cryptography.hazmat.primitives.asymmetric import rsa

        signing_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = self.jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key(), as_dict=True)
        transaction = {}
        hosts = []

        def callback(params, open_browser, finish):
            self.assertEqual(params["client_id"], "oaiapp_test" if hosts else auth.DYNAMIC_CLIENT)
            self.assertEqual("agent_name_hint" in params, not hosts)
            host = UUID(params["ext_agent_host_id"])
            self.assertEqual((host.version, host.urn), (4, params["ext_agent_host_id"]))
            hosts.append(host)
            params["redirect_uri"] = "http://127.0.0.1:3456/auth/callback"
            transaction.update(params)
            return finish({"code": "single-use", "client_id": "oaiapp_test"})

        def exchange(url, data, **kwargs):
            self.assertEqual(url, auth.TOKEN_URL)
            self.assertFalse(kwargs["allow_redirects"])
            challenge = urlsafe_b64encode(hashlib.sha256(data["code_verifier"].encode()).digest()).decode().rstrip("=")
            self.assertEqual(challenge, transaction["code_challenge"])
            self.assertEqual(data["redirect_uri"], transaction["redirect_uri"])
            claims = {
                "sub": "owner",
                "iss": auth.ISSUER,
                "aud": data["client_id"],
                "exp": int(time.time()) + 600,
                "iat": int(time.time()),
                "nonce": transaction["nonce"],
            }
            token = self.jwt.encode(claims, signing_key, algorithm="RS256", headers={"kid": "fixture"})
            response = MagicMock(status_code=200)
            response.json.return_value = {
                "access_token": "access-fixture",
                "refresh_token": "refresh-fixture",
                "id_token": token,
                "scope": auth.SCOPES,
                "expires_in": 600,
                "token_type": "Bearer",
            }
            response.__enter__.return_value = response
            return response

        with (
            patch.object(auth, "browser_callback", side_effect=callback),
            patch.object(auth.requests, "post", side_effect=exchange),
            patch.object(auth, "get_json", return_value={"keys": [{**jwk, "kid": "fixture"}]}),
        ):
            auth.login()
            auth.login()
            self.assertEqual(hosts[0], hosts[1])
            self.assertEqual(auth.access(), ("oaiapp_test", "access-fixture"))
            self.assertNotIn("fixture", json.dumps(auth.status()))
            with auth.accounts() as store:
                if os.name == "nt":
                    self.assertNotIn(b"refresh-fixture", store.path.read_bytes())
                else:
                    self.assertEqual(store.path.stat().st_mode & 0o777, 0o600)
                id_token = store.state["accounts"]["oaiapp_test"]["grant"]["id_token"]
            with self.assertRaises(ConfigError):
                auth.verified_identity(id_token, "oaiapp_test", "different-nonce")

    def test_expired_grant_rotates_once_and_unconfirmed_logout_preserves_it(self):
        with auth.accounts() as store:
            state = store.state
            old = {"expires_at": 0, "refresh_token": "old", "scope": auth.SCOPES}
            state["active"] = "first"
            state["accounts"]["first"] = {"subject": "a", "label": "A", "grant": old}
            store.save()
        new = {**old, "access_token": "new-access", "refresh_token": "rotated", "expires_at": time.time() + 600}
        with patch.object(auth, "token_grant", return_value=new) as exchange:
            self.assertEqual(auth.access(), auth.access())
            exchange.assert_called_once_with({"grant_type": "refresh_token", "client_id": "first", "refresh_token": "old"}, old)
        with (
            patch.object(auth, "get_json", return_value={"revocation_endpoint": auth.ISSUER + "/revoke"}),
            patch.object(auth.requests, "post") as revoke,
        ):
            revoke.return_value.__enter__.return_value.status_code = 503
            with self.assertRaises(RuntimeError):
                auth.logout()
            self.assertTrue(auth.status()["accounts"][0]["connected"])
            revoke.return_value.__enter__.return_value.status_code = 200
            auth.logout()
            self.assertEqual(revoke.call_args.kwargs["data"]["token"], "rotated")
            self.assertFalse(auth.status()["accounts"][0]["connected"])
            with self.assertRaises(ConfigError):
                auth.access()

    def test_missing_login_fails_before_the_microphone_or_api(self):
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-paid-key"}),
            patch("opticnerve.commands.brains.heard_or_typed_text") as mic,
            patch.object(auth.requests, "post") as api,
        ):
            self.assertEqual(main(["converse", "--provider", "chatgpt"]), 2)
            mic.assert_not_called()
            api.assert_not_called()


class ChatGPTResponseTests(unittest.TestCase):
    def test_partial_actions_never_escape_failed_or_incomplete_stream(self):
        for terminal in (
            b'data: {"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded"}}}',
            b'data: {"type":"response.incomplete"}',
            b"data: [DONE]",
        ):
            response = MagicMock()
            response.iter_lines.return_value = [
                b'data: {"type":"response.output_item.done","item":{"type":"function_call"}}',
                b"",
                terminal,
                b"",
            ]
            with self.assertRaises(RuntimeError):
                chatgpt.completed_output(response)

    def test_stateless_tool_result_replays_reasoning_and_image_with_correct_call_id(self):
        image = "iVBORw0KGgoAAAANSUhEUgAAAAE="
        items = [{"type": "reasoning", "encrypted_content": "opaque"}, {"type": "function_call", "call_id": "call1"}]
        messages = [
            {"role": "system", "content": "test"},
            {"role": "user", "content": "look"},
            {"role": "assistant", "response_items": items},
            {"role": "tool", "tool_call_id": "call1", "content": "fresh image", "images": [image]},
        ]
        result = chatgpt.response_inputs(messages)
        self.assertEqual(result[1:3], items)
        self.assertEqual(result[-1]["call_id"], "call1")
        self.assertEqual(result[-1]["output"][1]["image_url"], "data:image/png;base64," + image)
