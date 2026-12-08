"""The panel's local HTTPS address and the private certificate kept in its bridge home."""

from __future__ import annotations

import ipaddress
import os
import socket
import ssl
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .. import paths
from ..discovery import HOSTNAME_RE
from ..errors import ConfigError
from ..files import exclusive_lock, write_atomic
from ..proc import uv_sync_hint

PRIVATE = tuple(ipaddress.ip_network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


def local_client(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback or address.is_link_local or any(address in net for net in PRIVATE)


def address() -> str:
    host = os.getenv("OPTICNERVE_PANEL_ADDRESS", "").strip().lower()
    if host:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            if HOSTNAME_RE.fullmatch(host) and not host.replace(".", "").isdigit():
                return host
        else:
            if local_client(host) and "%" not in host:
                return str(ip)
        raise ConfigError("OPTICNERVE_PANEL_ADDRESS must be a local IP address or a bare LAN hostname.")
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists() or os.environ.get("container"):
        raise ConfigError("Set OPTICNERVE_PANEL_ADDRESS to the host computer's LAN address when running in a container.")
    try:
        # Ask the kernel which local address it would use. No datagram leaves this computer.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect(("192.0.2.1", 9))
            host = route.getsockname()[0]
    except OSError as exc:
        raise ConfigError("Set OPTICNERVE_PANEL_ADDRESS to this computer's LAN address.") from exc
    if not local_client(host) or ipaddress.ip_address(host).is_loopback:
        raise ConfigError("Set OPTICNERVE_PANEL_ADDRESS to this computer's LAN address.")
    return host


def port() -> int:
    try:
        value = int(os.getenv("OPTICNERVE_PANEL_PORT", "8470"))
        if 1 <= value <= 65535:
            return value
    except ValueError:
        pass
    raise ConfigError("OPTICNERVE_PANEL_PORT must be an integer from 1 to 65535.")


def authority(host: str, number: int) -> str:
    name = f"[{host}]" if ":" in host else host
    return name if number == 443 else f"{name}:{number}"


def context(host: str) -> ssl.SSLContext:
    folder = paths.home() / "panel"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with exclusive_lock(folder / "https.lock", 5, lambda: RuntimeError("Another panel is preparing the HTTPS certificate.")):
        path = folder / "https.pem"
        try:
            return _load_context(host, path)
        except (ValueError, ssl.SSLError) as exc:
            raise ConfigError(
                f"Cannot use the panel certificate in {path}. Move the damaged file aside and restart the panel."
            ) from exc


def _load_context(host: str, path: Path) -> ssl.SSLContext:
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError as exc:
        raise ConfigError(f"The panel needs cryptography. Install it with: {uv_sync_hint('panel')}") from exc
    names = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        x509.IPAddress(ipaddress.ip_address("::1")),
    ]
    try:
        advertised = x509.IPAddress(ipaddress.ip_address(host))
    except ValueError:
        advertised = x509.DNSName(host)
    if advertised not in names:
        names.append(advertised)
    now = datetime.now(timezone.utc)
    cert = x509.load_pem_x509_certificate(path.read_bytes()) if path.exists() else None
    if (
        cert is None
        or set(cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value) != set(names)
        or cert.not_valid_after_utc <= now
    ):
        key = ec.generate_private_key(ec.SECP256R1())
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Local home panel")])
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName(names), critical=False)
            .sign(key, hashes.SHA256())
        )
        pem = serialization.Encoding.PEM
        write_atomic(
            path, cert.public_bytes(pem) + key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        )
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(path)
    return ctx
