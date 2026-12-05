"""Join the Pocket AP through Native Wi-Fi, without exposing its password.

Uses Windows' current-user, manual-connect profile storage. Requires a separate
Internet connection for cloud voice (Ethernet or another adapter). Nothing
changes firewall rules, default metrics, location permissions, or global settings.
"""

from __future__ import annotations

import ctypes
import socket
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from xml.sax.saxutils import escape

from ..errors import ConfigError


class Guid(ctypes.Structure):
    _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]


class Interface(ctypes.Structure):
    _fields_ = [("guid", Guid), ("description", ctypes.c_wchar * 256), ("state", ctypes.c_uint)]


class Connection(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint),
        ("profile", wintypes.LPCWSTR),
        ("ssid", ctypes.c_void_p),
        ("bssids", ctypes.c_void_p),
        ("bss_type", ctypes.c_uint),
        ("flags", wintypes.DWORD),
    ]


class Notification(ctypes.Structure):
    _fields_ = [
        ("source", wintypes.DWORD),
        ("code", wintypes.DWORD),
        ("guid", Guid),
        ("size", wintypes.DWORD),
        ("data", ctypes.c_void_p),
    ]


class Ssid(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("value", ctypes.c_ubyte * 32)]


class ConnectionNotification(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint),
        ("profile", ctypes.c_wchar * 256),
        ("ssid", Ssid),
        ("bss_type", ctypes.c_uint),
        ("security", wintypes.BOOL),
        ("reason", wintypes.DWORD),
        ("flags", wintypes.DWORD),
    ]


def renew_camera_lease(guid: Guid):
    """Acquire a fresh DHCP lease on the selected Wi-Fi adapter before opening sockets."""
    api = ctypes.WinDLL("iphlpapi.dll")
    luid = ctypes.c_uint64()
    alias = ctypes.create_unicode_buffer(257)
    if api.ConvertInterfaceGuidToLuid(ctypes.byref(guid), ctypes.byref(luid)) or api.ConvertInterfaceLuidToAlias(
        ctypes.byref(luid), alias, len(alias)
    ):
        raise RuntimeError("Windows could not identify the selected Wi-Fi adapter for DHCP")
    if not alias.value or any(char in alias.value for char in "*?"):
        raise RuntimeError("The selected Wi-Fi adapter needs an unambiguous name for DHCP")
    # Windows reinstates an old per-SSID lease immediately after association.
    # The Pocket can NACK it two seconds later, invalidating already-open sockets.
    # Release/renew is one connection-setup operation, never a session retry.
    for operation in ("/release", "/renew"):
        try:
            subprocess.run(
                ["ipconfig.exe", operation, alias.value],
                check=True,
                capture_output=True,
                timeout=20,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                "Windows could not acquire a fresh DHCP lease from the Pocket on the selected Wi-Fi adapter"
            ) from exc


def join_camera_wifi(ssid: str, password: str, interface: str = ""):
    if sys.platform != "win32":
        raise ConfigError(
            "Automatic desktop Wi-Fi joining currently supports Windows; join the Pocket AP before using --wifi-host"
        )
    api = ctypes.WinDLL("wlanapi.dll")
    handle = wintypes.HANDLE()
    version = wintypes.DWORD()

    def checked(code, operation):
        if code:
            raise RuntimeError(f"Windows {operation} failed ({code}); check Wi-Fi is enabled and the Pocket is on")

    checked(api.WlanOpenHandle(2, None, ctypes.byref(version), ctypes.byref(handle)), "WlanOpenHandle")
    try:
        pointer = ctypes.c_void_p()
        checked(api.WlanEnumInterfaces(handle, None, ctypes.byref(pointer)), "WlanEnumInterfaces")
        try:
            count = ctypes.cast(pointer, ctypes.POINTER(wintypes.DWORD))[0]
            if not 0 < count <= 32:
                raise ConfigError("No usable Wi-Fi adapter")
            entries = ctypes.cast(pointer.value + 8, ctypes.POINTER(Interface * count)).contents
            choices = [entry for entry in entries if not interface or entry.description == interface]
            if len(choices) != 1:
                raise ConfigError(
                    "Select one adapter with --wifi-interface: " + "; ".join(entry.description for entry in entries)
                )
            guid = Guid.from_buffer_copy(choices[0].guid)
        finally:
            api.WlanFreeMemory(pointer)
        xml = (
            '<?xml version="1.0"?><WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">'
            f"<name>{escape(ssid)}</name><SSIDConfig><SSID><name>{escape(ssid)}</name></SSID></SSIDConfig>"
            "<connectionType>ESS</connectionType><connectionMode>manual</connectionMode><MSM><security>"
            "<authEncryption><authentication>WPA2PSK</authentication><encryption>AES</encryption>"
            "<useOneX>false</useOneX></authEncryption><sharedKey><keyType>passPhrase</keyType>"
            f"<protected>false</protected><keyMaterial>{escape(password)}</keyMaterial></sharedKey>"
            "</security></MSM></WLANProfile>"
        )
        reason = wintypes.DWORD()
        checked(
            api.WlanSetProfile(handle, ctypes.byref(guid), 2, ctypes.c_wchar_p(xml), None, True, None, ctypes.byref(reason)),
            "WlanSetProfile",
        )
        parameters = Connection(0, ssid, None, None, 1, 0)
        connected = threading.Event()
        failed = threading.Event()
        callback_type = ctypes.WINFUNCTYPE(None, ctypes.POINTER(Notification), ctypes.c_void_p)

        def notification(pointer, _context):
            event = pointer.contents
            if (
                bytes(event.guid) != bytes(guid)
                or event.source != 8
                or event.code not in (10, 11)
                or not event.data
                or event.size < ctypes.sizeof(ConnectionNotification)
            ):
                return
            details = ctypes.cast(event.data, ctypes.POINTER(ConnectionNotification)).contents
            if details.profile != ssid or bytes(details.ssid.value[: details.ssid.length]) != ssid.encode("utf-8"):
                return
            if event.code == 11 or details.reason != 0:
                failed.set()
            connected.set()

        callback = callback_type(notification)
        checked(api.WlanRegisterNotification(handle, 8, True, callback, None, None, None), "WlanRegisterNotification")
        checked(api.WlanConnect(handle, ctypes.byref(guid), ctypes.byref(parameters), None), "WlanConnect")
        if not connected.wait(25) or failed.is_set():
            raise RuntimeError("Windows did not finish connecting to the Pocket AP")
        renew_camera_lease(guid)
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                route.connect(("192.168.2.1", 9004))
                address = route.getsockname()[0]
                if address.startswith("192.168.2."):
                    return
            time.sleep(0.1)
        raise RuntimeError("Windows did not establish a route to the Pocket AP within 25 seconds")
    finally:
        api.WlanCloseHandle(handle, None)
