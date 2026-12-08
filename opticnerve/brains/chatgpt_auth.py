"""Sign in with ChatGPT using the public, open-source client flow."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
import time
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4

import requests

from .. import paths
from ..errors import ConfigError
from ..launcher import cli_name
from ..proc import uv_sync_hint

ISSUER = "https://auth.openai.com"
API = "https://api.openai.com/v1"
TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PLAN_SCOPE
DYNAMIC_CLIENT = "dynamic_agent_client"


def dependencies():
    try:
        import jwt
        from filelock import FileLock
        from jwt.algorithms import RSAAlgorithm  # Requires the crypto extra.

        if os.name == "nt":
            import win32crypt
        else:
            win32crypt = None
    except ImportError as exc:
        raise ConfigError(f"ChatGPT sign-in requires the chatgpt extra. {uv_sync_hint('chatgpt')}") from exc
    return jwt, RSAAlgorithm, FileLock, win32crypt


class Accounts:
    def __init__(self, path: Path, crypto):
        self.path = path
        self.crypto = crypto
        if path.exists():
            data = path.read_bytes()
            if crypto:
                data = crypto.CryptUnprotectData(data, None, None, None, 1)[1]
            self.state = json.loads(data)
        else:
            self.state = {"host_id": uuid4().urn, "active": None, "accounts": {}}

    def save(self):
        data = json.dumps(self.state, allow_nan=False).encode()
        if self.crypto:
            data = self.crypto.CryptProtectData(data, "Opticnerve", None, None, None, 1)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)


@contextmanager
def accounts():
    _, _, file_lock, crypto = dependencies()
    directory = paths.home() / "chatgpt-accounts"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(str(directory / "accounts.lock"), timeout=10):
        yield Accounts(directory / "accounts.dat", crypto)


def check_response(response):
    if response.status_code == 200:
        return
    try:
        error = response.json().get("error")
        code = error.get("code") if isinstance(error, dict) else error
    except (ValueError, AttributeError):
        code = None
    raise provider_error(code, f"HTTP {response.status_code}")


def provider_error(code, status):
    detail = code if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_\-]{1,100}", code) else status
    return RuntimeError(f"ChatGPT request failed ({detail}). Check your plan limits or run 'chatgpt login' to reconnect.")


def get_json(url, token=None):
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with requests.get(url, headers=headers, timeout=20, allow_redirects=False) as response:
        check_response(response)
        return response.json()


def token_grant(data, previous=None):
    with requests.post(TOKEN_URL, data={**data, "resource": API}, timeout=20, allow_redirects=False) as response:
        check_response(response)
        token = response.json()
    old = previous or {}
    scopes = token.get("scope", old.get("scope", ""))
    refresh = token.get("refresh_token", old.get("refresh_token"))
    if not isinstance(scopes, str) or PLAN_SCOPE not in scopes.split():
        raise ConfigError("ChatGPT plan access was not granted. Enable plan usage when signing in.")
    if (
        str(token.get("token_type", "")).lower() != "bearer"
        or not isinstance(token.get("access_token"), str)
        or not token["access_token"]
        or not isinstance(refresh, str)
        or not refresh
        or type(token.get("expires_in")) is not int
        or token["expires_in"] <= 0
    ):
        raise RuntimeError("ChatGPT returned an incomplete token grant. Sign in again.")
    return {
        "access_token": token["access_token"],
        "refresh_token": refresh,
        "id_token": token.get("id_token", old.get("id_token")),
        "scope": scopes,
        "expires_at": time.time() + token["expires_in"],
    }


def verified_identity(id_token, client, nonce):
    jwt, rsa, _, _ = dependencies()
    try:
        header = jwt.get_unverified_header(id_token)
        keys = get_json(ISSUER + "/.well-known/jwks.json")["keys"]
        key = next(k for k in keys if k.get("kid") == header["kid"] and k.get("kty") == "RSA")
        identity = jwt.decode(
            id_token,
            rsa.from_jwk(key),
            algorithms=["RS256"],
            audience=client,
            issuer=ISSUER,
            options={"require": ["sub", "exp", "iat", "nonce"]},
        )
        if not identity["sub"] or not secrets.compare_digest(identity["nonce"], nonce):
            raise ValueError("Invalid identity")
        return identity
    except (jwt.PyJWTError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise ConfigError("Could not verify the ChatGPT account. Start sign-in again.") from exc


def browser_callback(params, open_browser, finish):
    """Listen before opening the browser. Only the short loopback URL is printed."""
    connected = None
    failure = None

    class Callback(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args):
            pass  # Callback query strings contain single-use credentials.

        def reply(self, status, body, location=None):
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            if location:
                self.send_header("Location", location)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            nonlocal connected, failure
            url = urlsplit(self.path)
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.reply(400, "Invalid host.")
            elif url.path == "/":
                self.reply(
                    200,
                    "<title>Sign in with ChatGPT</title><h1>Opticnerve</h1>"
                    "<p>Connect your personal ChatGPT plan to this bridge.</p>"
                    "<p><a href='/continue'>Continue with ChatGPT</a></p>",
                )
            elif url.path == "/continue":
                self.reply(302, "", ISSUER + "/api/accounts/authorize?" + urlencode(params))
            elif url.path == "/auth/callback":
                query = parse_qs(url.query)
                state = query.get("state", [""])[0]
                if any(len(values) != 1 for values in query.values()) or not secrets.compare_digest(
                    state.encode(), params["state"].encode()
                ):
                    self.reply(400, "Invalid sign-in request.")
                    return
                try:
                    if "error" in query or not query.get("code"):
                        raise ConfigError("ChatGPT sign-in was declined. Run 'chatgpt login' to start again.")
                    connected = finish({key: values[0] for key, values in query.items()})
                except Exception as exc:
                    failure = exc
                    self.reply(
                        400, "<title>Sign-in unsuccessful</title><h1>Sign-in unsuccessful</h1>See the terminal for details."
                    )
                else:
                    self.reply(
                        200, "<title>ChatGPT connected</title><h1>ChatGPT connected to Opticnerve</h1>You can close this tab."
                    )
            else:
                self.reply(404, "Page not found.")

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        server.timeout = 0.5
        local_url = f"http://127.0.0.1:{server.server_port}"
        params["redirect_uri"] = local_url + "/auth/callback"
        print(
            f"Sign in with ChatGPT. Open {local_url}/ on this computer and choose Continue with ChatGPT.",
            file=sys.stderr,
            flush=True,
        )
        if open_browser:
            webbrowser.open(local_url + "/")
        deadline = time.monotonic() + 300
        while connected is None and failure is None and time.monotonic() < deadline:
            server.handle_request()
    if failure is not None:
        raise failure
    if connected is None:
        raise ConfigError("ChatGPT sign-in expired. Run 'chatgpt login' to start again.")
    return connected


def login(account_id=None, new=False, open_browser=True):
    with accounts() as store:
        state = store.state
        selected = None if new else (account_id or state["active"])
        if selected and selected not in state["accounts"]:
            raise ConfigError("Unknown ChatGPT account. Run 'chatgpt status' to list saved registrations.")
        previous = state["accounts"].get(selected, {})
        if not store.path.exists():
            store.save()  # The host ID must survive an interrupted first sign-in.
        verifier, nonce = secrets.token_urlsafe(64), secrets.token_urlsafe(32)
        params = {
            "client_id": selected or DYNAMIC_CLIENT,
            "ext_agent_host_id": state["host_id"],
            "response_type": "code",
            "scope": SCOPES,
            "resource": API,
            "state": secrets.token_urlsafe(32),
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("="),
        }
        if not selected:
            params["agent_name_hint"] = "Opticnerve"
        elif previous.get("grant", {}).get("id_token"):
            params["id_token_hint"] = previous["grant"]["id_token"]

        def finish(result):
            client = result.get("client_id", selected)
            if not client or client == DYNAMIC_CLIENT or (selected and selected != client):
                raise ConfigError("ChatGPT returned an invalid client registration. Start sign-in again.")
            grant = token_grant(
                {
                    "grant_type": "authorization_code",
                    "client_id": client,
                    "code": result["code"],
                    "code_verifier": verifier,
                    "redirect_uri": params["redirect_uri"],
                }
            )
            identity = verified_identity(grant["id_token"], client, nonce)
            existing = state["accounts"].get(client)
            if existing and existing["subject"] != identity["sub"]:
                raise ConfigError("The verified identity does not match this ChatGPT registration.")
            state["accounts"][client] = {
                "subject": identity["sub"],
                "label": identity.get("email") or "ChatGPT account",
                "grant": grant,
            }
            state["active"] = client
            store.save()
            return {"connected": True, "account": client}

        return browser_callback(params, open_browser, finish)


def status():
    with accounts() as store:
        return {
            "active": store.state["active"],
            "accounts": [
                {"id": key, "label": item["label"], "connected": bool(item.get("grant"))}
                for key, item in store.state["accounts"].items()
            ],
        }


def access(expected=None):
    with accounts() as store:
        active = store.state["active"]
        account = store.state["accounts"].get(active, {})
        if not account.get("grant") or (expected and expected != active):
            raise ConfigError(f"Select your ChatGPT account with '{cli_name()} chatgpt login' before starting a turn.")
        grant = account["grant"]
        if time.time() + 60 >= grant["expires_at"]:
            grant = token_grant(
                {"grant_type": "refresh_token", "client_id": active, "refresh_token": grant["refresh_token"]}, grant
            )
            account["grant"] = grant
            store.save()
        return active, grant["access_token"]


def models(token):
    catalog = get_json(API + "/models", token).get("models")
    if not isinstance(catalog, list):
        raise RuntimeError("ChatGPT returned an invalid model catalog.")
    visible = [m for m in catalog if isinstance(m, dict) and m.get("visibility") == "list" and m.get("slug")]
    if not visible:
        raise ConfigError("This ChatGPT account has no models available for plan usage.")
    return visible


def logout(account_id=None):
    with accounts() as store:
        client = account_id or store.state["active"]
        account = store.state["accounts"].get(client)
        if not account or not account.get("grant"):
            raise ConfigError("This ChatGPT account is not connected.")
        url = get_json(ISSUER + "/.well-known/openid-configuration").get("revocation_endpoint", "")
        endpoint = urlsplit(url)
        if endpoint.scheme != "https" or endpoint.netloc != "auth.openai.com" or not endpoint.path.startswith("/"):
            raise RuntimeError("OpenAI did not provide a trusted session revocation endpoint.")
        with requests.post(
            url,
            data={"client_id": client, "token": account["grant"]["refresh_token"], "token_type_hint": "refresh_token"},
            timeout=20,
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    "ChatGPT did not confirm sign-out. Run 'chatgpt logout' again or disconnect in ChatGPT settings."
                )
        account.pop("grant")
        store.save()
        return {"connected": False, "account": client}
