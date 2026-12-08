"""Threaded HTTPS server for one place's local home panel."""

from __future__ import annotations

import inspect
import json
import logging
import math
import mimetypes
import re
import socket
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import get_args, get_origin, get_type_hints
from urllib.parse import parse_qs, unquote, urlsplit

from ..config import Config
from ..errors import ConfigError
from ..products import ProductProfile
from . import devices, tls
from .control import PanelControl, PanelError
from .home import Home

WEB = Path(__file__).with_name("web")
CSP = (
    "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
    "style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
STATUS = {
    "not_paired": 401,
    "pin_required": 403,
    "pin_wrong": 403,
    "pin_locked": 423,
    "not_allowed": 403,
    "not_found": 404,
    "invalid": 400,
    "busy": 409,
    "unavailable": 503,
    "internal": 500,
}
CONTROL = set(
    "state set_mode routine set_routine set_away spots save_spot delete_spot move go_to_spot chat day days games start_game game "
    "stop_game start_enrollment enrollment".split()
)
HOME = set(
    "me pin_unlock set_pin people set_switches facts forget_fact delete_person settings update_settings set_secret devices "
    "add_device revoke_device check discover_cameras add_camera advanced update_advanced fetch_model relay link_alerts "
    "finish_alerts_link test_alert".split()
)
OWNER = set(
    "routine set_routine set_away save_spot delete_spot start_enrollment enrollment pin_unlock set_pin delete_person settings "
    "update_settings set_secret devices add_device revoke_device check discover_cameras add_camera advanced update_advanced "
    "fetch_model relay link_alerts finish_alerts_link test_alert".split()
)
PIN = {"set_pin", "delete_person", "set_secret", "add_device", "add_camera", "link_alerts"}
HASHED = re.compile(r"(?:^|[.-])[0-9a-fA-F]{8,64}(?=[.-])")
LOG = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 2 * 1024 * 1024


def validate_call(method: str, params: dict):
    definition = getattr(PanelControl if method in CONTROL else Home, method)
    positional = (None, None) if method in CONTROL else (None,)
    try:
        inspect.signature(definition).bind(*positional, **params)
    except TypeError:
        raise PanelError("invalid", "Check the parameters of this method.") from None
    hints = get_type_hints(definition)
    for key, value in params.items():
        kind = hints[key]
        if value is None and type(None) in get_args(kind):
            continue
        if type(None) in get_args(kind):
            kind = next(t for t in get_args(kind) if t is not type(None))
        kind = get_origin(kind) or kind
        if kind is float:
            if type(value) in (int, float) and -1 <= value <= 1:
                continue
        elif isinstance(value, kind):
            continue
        raise PanelError("invalid", "A parameter has the wrong type or value.")


class _HTTP(ThreadingHTTPServer):
    # Let an accepted control call finish before live releases its control and cameras.
    daemon_threads = False

    def verify_request(self, request, client_address):
        return tls.local_client(client_address[0])

    def handle_error(self, request, client_address):
        # TLS disconnects and malformed requests can contain arbitrary private data.
        LOG.warning("A panel connection ended before its request completed.")


class _Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, format, *args):
        # The query of /api/qr carries a one-use code. Never log request lines or headers.
        pass

    def end_headers(self):
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "microphone=(self), camera=(), geolocation=()")
        super().end_headers()

    def reply(self, data: bytes, kind: str, *, status=200, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def json(self, value, **options):
        self.reply(json.dumps(value, allow_nan=False).encode(), "application/json; charset=utf-8", **options)

    def error(self, code, message, **details):
        self.json({"error": {"code": code, "message": message, **details}}, status=STATUS[code])
        if self.command == "POST" and not getattr(self, "body_read", False):
            # An early refusal may cross the client's upload. Closing with those bytes still in the
            # socket can reset the connection on Windows and discard the error we just sent.
            pending = self.content_length()
            if pending is not None and 0 < pending <= MAX_AUDIO_BYTES:
                self.connection.settimeout(1)
                try:
                    self.rfile.read(pending)
                except OSError:
                    self.close_connection = True

    def send_error(self, code, message=None, explain=None):
        self.json({"error": {"code": "invalid", "message": "Invalid HTTP request."}}, status=code)

    def content_length(self):
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding") or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,9}", lengths[0]):
            return None
        return int(lengths[0])

    def body(self, limit):
        size = self.content_length()
        if size is None:
            raise PanelError("invalid", "Give the request body's length.")
        if not 0 < size <= limit:
            raise PanelError("invalid", "The body is empty or too large.")
        self.body_read = True
        data = self.rfile.read(size)
        if len(data) != size:
            raise PanelError("invalid", "Incomplete request body.")
        return data

    def object(self):
        if self.headers.get_content_type() != "application/json":
            raise PanelError("invalid", "Send a JSON object.")
        try:
            value = json.loads(self.body(65536).decode("utf-8"), parse_constant=finite_float, parse_float=finite_float)
        except (UnicodeError, ValueError, RecursionError):
            raise PanelError("invalid", "Send valid UTF-8 JSON.") from None
        if not isinstance(value, dict):
            raise PanelError("invalid", "Send a JSON object.")
        return value

    def static(self, path):
        name = "index.html" if path in {"/", "/pair"} else unquote(path).lstrip("/")
        if any(c in name for c in ("\\", ":", "\x00")) or any(p in {"", ".", ".."} for p in name.split("/")):
            raise PanelError("not_found")
        root = WEB.resolve()
        file = (root / name).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise PanelError("not_found")
        kind = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}.get(file.suffix)
        kind = kind or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        cache = "public, max-age=31536000, immutable" if HASHED.search(file.name) else "no-cache"
        self.reply(file.read_bytes(), kind, cache=cache)

    def dispatch(self):
        panel = self.server.panel
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in panel.hosts:
            raise PanelError("not_allowed", "Open the local address shown when pairing.")
        target = urlsplit(self.path)
        if not target.path.startswith("/api/"):
            if self.command not in {"GET", "HEAD"}:
                raise PanelError("not_found")
            return self.static(target.path)
        origin = self.headers.get_all("Origin", [])
        same_origin_get = self.command == "GET" and not origin and self.headers.get_all("Sec-Fetch-Site") == ["same-origin"]
        if self.headers.get_all("X-Panel") != ["1"] or (origin != ["https://" + hosts[0].lower()] and not same_origin_get):
            raise PanelError("not_allowed", "Open the panel on its own HTTPS origin.")
        path = target.path
        if self.command == "GET" and path == "/api/brand":
            p = panel.product
            return self.json(
                {
                    "product": p.name if p else "opticnerve",
                    "theme": p.panel["theme"] if p and p.panel else None,
                    "languages": ["es", "en"],
                }
            )
        if self.command == "POST" and path == "/api/pair":
            data = self.object()
            if set(data) != {"code"} or not isinstance(data["code"], str):
                raise PanelError("invalid", "Give the pairing code.")
            token, device, viewer = devices.pair(data["code"], self.client_address[0], panel.config.place)
            return self.json(
                {"result": Home(panel.config, panel.origin, token, device, viewer, panel.product).me(), "token": token}
            )
        # A header, not a cookie: browsers send a host's cookies to every port of it, while the page keeps
        # this token in its own origin's storage.
        auth = self.headers.get_all("Authorization", [])
        token = auth[0].removeprefix("Bearer ") if len(auth) == 1 and auth[0].startswith("Bearer ") else ""
        device, viewer = devices.authenticate(token, panel.config.place)
        home = Home(panel.config, panel.origin, token, device, viewer, panel.product)
        if self.command == "POST" and path.startswith("/api/call/"):
            method = path.removeprefix("/api/call/")
            if method not in HOME and method not in CONTROL:
                raise PanelError("not_found", "Unknown panel method.")
            if method in OWNER and not viewer.owner:
                raise PanelError("not_allowed", "This method needs the owner.")
            params = self.object()
            validate_call(method, params)
            if method == "check" and panel.control.mode == "privacy":
                raise PanelError("unavailable", "The check opens the cameras: leave Privacy first.")
            if method in PIN or (method == "update_settings" and "privacy" in params["changes"]):
                home.require_pin()
            if method in CONTROL:
                result = getattr(panel.control, method)(viewer, **params)
            else:
                result = getattr(home, method)(**params)
                if method == "update_settings" and params["changes"].get("privacy", {}).get("keep_sounds") is False:
                    panel.control.keep_sounds = False
            return self.json({"result": result})
        if self.command == "POST" and path == "/api/transcribe":
            kind = self.headers.get_content_type()
            if kind not in {"audio/webm", "audio/ogg", "audio/mp4", "audio/wav"}:
                raise PanelError("invalid", "Send WebM, Ogg, MP4 or WAV audio.")
            return self.json({"result": panel.control.transcribe(viewer, self.body(MAX_AUDIO_BYTES), kind)})
        if self.command == "GET" and path in {"/api/clip", "/api/qr", "/api/frame"}:
            if path != "/api/frame" and not viewer.owner:
                raise PanelError("not_allowed", "This resource needs the owner.")
            query = parse_qs(target.query)
            key = {"/api/clip": "id", "/api/qr": "code", "/api/frame": "camera"}[path]
            if set(query) != {key} or len(query[key]) != 1:
                raise PanelError("invalid", "Give the requested resource ID.")
            value = query[key][0]
            if path == "/api/frame":
                return self.reply(panel.control.frame(viewer, value), "image/jpeg")
            if path == "/api/clip":
                return self.reply(*panel.control.clip(viewer, value))
            if not devices.valid_code(value, panel.config.place):
                raise PanelError("not_found")
            return self.reply(devices.qr_svg(f"{panel.origin}/pair#{value}"), "image/svg+xml")
        raise PanelError("not_found")

    def do_GET(self):
        try:
            self.dispatch()
        except devices.AccessError as exc:
            self.error(exc.code, exc.code.replace("_", " ").capitalize() + ".", **exc.details)
        except PanelError as exc:
            self.error(exc.code, exc.message)
        except ConfigError:
            self.error("invalid", "Check the supplied values and local configuration.")
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as exc:
            # Include the failing code location, never request parameters or exception text.
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            LOG.error("Panel request failed (%s in %s:%s).", type(exc).__name__, frame.name, frame.lineno)
            self.error("internal", "The panel could not complete the request.")

    do_POST = do_GET
    do_HEAD = do_GET


def finite_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Expected a finite number.")
    return value


class PanelServer:
    def __init__(self, config: Config, control: PanelControl, *, product: ProductProfile | None):
        self.config = config
        self.control = control
        self.product = product
        self.http = None
        self.thread = None

    def start(self) -> None:
        if self.http is not None:
            raise RuntimeError("The home panel is already running.")
        address, port = tls.address(), tls.port()
        context = tls.context(address)
        server_type = _HTTP
        bind = "127.0.0.1" if address in {"localhost", "127.0.0.1"} else "0.0.0.0"
        if ":" in address:

            class IPv6Server(_HTTP):
                address_family = socket.AF_INET6

            server_type = IPv6Server
            bind = "::1" if address == "::1" else "::"
        try:
            http = server_type((bind, port), _Handler)
        except OSError as exc:
            raise RuntimeError(f"Cannot start the HTTPS panel on port {port}: {exc}") from exc
        try:
            http.panel = self
            http.socket = context.wrap_socket(http.socket, server_side=True, do_handshake_on_connect=False)
            port = http.server_port
            self.origin = "https://" + tls.authority(address, port)
            self.hosts = {tls.authority(host, port) for host in (address, "localhost", "127.0.0.1", "::1")}
            self.thread = threading.Thread(target=http.serve_forever, name="home-panel", daemon=True)
            self.thread.start()
            self.http = http
        except BaseException:
            http.server_close()
            raise

    def close(self) -> None:
        if self.http is not None:
            self.http.shutdown()
            self.http.server_close()
            self.thread.join()
            self.http = self.thread = None
