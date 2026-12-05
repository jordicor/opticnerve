"""Find ONVIF cameras on the local network with WS-Discovery (standard library only).

The bridge multicasts one SOAP Probe for NetworkVideoTransmitter devices to
239.255.255.250:3702 and collects the unicast ProbeMatch answers for a few seconds.
Tapo cameras answer with their ONVIF service address (port 2020 on TP-Link).

Any device on the network can answer, with any content. Every text taken from an
answer is made printable and bounded before it reaches the terminal or the JSON
output, and a device whose advertised address is not the one it answered from is
flagged, because the setup wizard sends the camera credentials to the chosen host.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
import uuid
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

from .errors import ConfigError

WS_DISCOVERY_ADDRESS = "239.255.255.250"
WS_DISCOVERY_PORT = 3702
DEFAULT_TIMEOUT_SECONDS = 3.0
MAX_TIMEOUT_SECONDS = 30.0
MAX_DATAGRAM_BYTES = 65535
TPLINK_ONVIF_PORT = 2020
OPTICNERVE_MARKERS = ("tapo", "tp-link", "tplink", "tp-ipc")
SCOPE_KEYS = ("name", "hardware", "manufacturer", "location")
HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)
# Bounds for what an answer may put in the output.
MAX_TEXT_CHARS = 128
MAX_LIST_ITEMS = 32

PROBE_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
 xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
 xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
 <e:Header>
  <w:MessageID>{message_id}</w:MessageID>
  <w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
  <w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
 </e:Header>
 <e:Body>
  <d:Probe>
   <d:Types>dn:NetworkVideoTransmitter</d:Types>
  </d:Probe>
 </e:Body>
</e:Envelope>
"""


def probe_message(message_id: str) -> bytes:
    return PROBE_TEMPLATE.format(message_id=message_id).encode("utf-8")


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str:
    for child in element.iter():
        if _local_name(child.tag) == name:
            return (child.text or "").strip()
    return ""


def clean_text(text: str) -> str:
    """Network text made safe to print: every non-printable character (terminal escapes,
    line breaks, bidi overrides) becomes '?', and long text is cut."""
    cleaned = "".join(char if char.isprintable() else "?" for char in text)
    return cleaned if len(cleaned) <= MAX_TEXT_CHARS else cleaned[: MAX_TEXT_CHARS - 3] + "..."


def _clean_list(values: List[str]) -> List[str]:
    return [clean_text(value) for value in values[:MAX_LIST_ITEMS]]


def _scope_values(scopes: List[str]) -> Dict[str, str]:
    """First value of each onvif://www.onvif.org/<key>/<value> scope, URL-decoded and cleaned."""
    values: Dict[str, str] = {}
    for scope in scopes:
        parsed = urlparse(scope)
        if parsed.netloc.lower() != "www.onvif.org":
            continue
        key, _, value = parsed.path.strip("/").partition("/")
        key = key.lower()
        if key in SCOPE_KEYS and value and key not in values:
            values[key] = clean_text(unquote(value))
    return values


def _is_ipv4(host: str) -> bool:
    try:
        return isinstance(ipaddress.ip_address(host), ipaddress.IPv4Address)
    except ValueError:
        return False


def is_valid_host(host: str) -> bool:
    """A bare IP address or hostname: no scheme, port, path or credentials."""
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return bool(HOSTNAME_RE.fullmatch(host))


def _primary_address(xaddrs: List[str]) -> Tuple[Optional[str], Optional[int]]:
    """Host and port of the first IPv4 service address (devices may also list IPv6 ones)."""
    candidates = [urlparse(xaddr) for xaddr in xaddrs]
    candidates = [item for item in candidates if item.hostname]
    if not candidates:
        return None, None
    selected = next((item for item in candidates if _is_ipv4(item.hostname or "")), candidates[0])
    default_port = 443 if selected.scheme == "https" else 80
    return selected.hostname, selected.port or default_port


def is_likely_tapo(device: Dict[str, Any]) -> bool:
    text = " ".join([str(device.get(key) or "") for key in SCOPE_KEYS] + list(device.get("scopes") or [])).lower()
    return any(marker in text for marker in OPTICNERVE_MARKERS) or device.get("port") == TPLINK_ONVIF_PORT


def _parse_match(match: ET.Element) -> Dict[str, Any]:
    xaddrs = _child_text(match, "XAddrs").split()
    scopes = _child_text(match, "Scopes").split()
    host, port = _primary_address(xaddrs)
    if host is not None and not is_valid_host(host):
        host = None  # discover() then uses the address the answer came from.
    scope_values = _scope_values(scopes)
    device: Dict[str, Any] = {
        "host": host,
        "port": port,
        "xaddrs": _clean_list(xaddrs),
        "endpoint": clean_text(_child_text(match, "Address")) or None,
        "types": _clean_list(_child_text(match, "Types").split()),
        **{key: scope_values.get(key) for key in SCOPE_KEYS},
        "scopes": _clean_list(scopes),
    }
    device["likely_tapo"] = is_likely_tapo(device)
    return device


def parse_probe_match(xml_bytes: bytes) -> List[Dict[str, Any]]:
    """Every ProbeMatch in one WS-Discovery response. Raises ValueError for anything else."""
    if b"<!DOCTYPE" in xml_bytes.upper():
        raise ValueError("WS-Discovery responses must not contain a DOCTYPE")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"not valid XML ({exc})") from exc
    matches = [element for element in root.iter() if _local_name(element.tag) == "ProbeMatch"]
    if not matches:
        raise ValueError("no ProbeMatch in the response")
    return [_parse_match(match) for match in matches]


def _validate_timeout(timeout: float) -> None:
    if not 0.0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise ConfigError(f"Discovery timeout must be in (0, {MAX_TIMEOUT_SECONDS:g}] seconds; got {timeout}")


def _open_socket(interface: Optional[str]) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    # TTL 1 keeps the probe on the local network segment.
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
    if interface:
        if not _is_ipv4(interface):
            sock.close()
            raise ConfigError(f"--interface must be an IPv4 address of this computer, got {interface!r}")
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(interface))
    sock.bind((interface or "", 0))
    return sock


def discover(timeout: float = DEFAULT_TIMEOUT_SECONDS, interface: Optional[str] = None) -> Dict[str, Any]:
    """Probe the LAN once and return {"devices": [...], "ignored": [...]}.

    Devices are deduplicated by host, likely Tapo cameras first. "address" is where the
    answer came from; "host_differs_from_sender" is true when the device advertised
    another host, which a camera normally does not do. Answers that are not ONVIF
    ProbeMatches are listed in "ignored" with the reason.
    """
    _validate_timeout(timeout)
    devices: Dict[str, Dict[str, Any]] = {}
    ignored: List[Dict[str, str]] = []
    with _open_socket(interface) as sock:
        try:
            sock.sendto(probe_message(f"uuid:{uuid.uuid4()}"), (WS_DISCOVERY_ADDRESS, WS_DISCOVERY_PORT))
        except OSError as exc:
            raise RuntimeError(
                f"Could not send the WS-Discovery probe ({exc}). Check this computer is on the camera's network, "
                "or pass --interface <this computer's LAN IP>."
            ) from exc
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sock.settimeout(remaining)
            try:
                data, (sender, _port) = sock.recvfrom(MAX_DATAGRAM_BYTES)
            except TimeoutError:
                break
            try:
                matches = parse_probe_match(data)
            except ValueError as exc:
                ignored.append({"from": sender, "reason": str(exc)})
                continue
            for device in matches:
                device["host"] = device["host"] or sender
                device["address"] = sender
                device["host_differs_from_sender"] = device["host"] != sender
                devices.setdefault(device["host"], device)
    ordered = sorted(devices.values(), key=lambda item: (not item["likely_tapo"], item["host"]))
    return {"devices": ordered, "ignored": ignored}


def describe_device(device: Dict[str, Any]) -> str:
    label = " / ".join(str(device[key]) for key in ("name", "hardware", "manufacturer") if device.get(key)) or "ONVIF device"
    tapo = "  (likely Tapo)" if device.get("likely_tapo") else ""
    sender = f"  [WARNING: the answer came from {device['address']}]" if device.get("host_differs_from_sender") else ""
    return f"{device['host']:<15}  port {device.get('port') or '?':<5}  {label}{tapo}{sender}"
