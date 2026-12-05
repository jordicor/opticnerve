"""Pocket 3 pairing and Wi-Fi wakeup. Credentials stay in memory."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from ..errors import ConfigError
from ..proc import uv_sync_hint
from .protocol import APP_INFO, PAIR_PAYLOAD, Message, MessageReader

CONTROL = "0000fff4-0000-1000-8000-00805f9b34fb"
DATA = "0000fff5-0000-1000-8000-00805f9b34fb"


def bleak_types():
    try:
        from bleak import BleakClient, BleakScanner
    except ImportError as exc:
        raise ConfigError(f"Pocket pairing needs Bluetooth support: {uv_sync_hint('companion')}") from exc
    return BleakClient, BleakScanner


def is_pocket(device, advertisement) -> bool:
    manufacturer = advertisement.manufacturer_data.get(0x08AA, b"")
    return manufacturer[:2] == b"\x20\x00" or (advertisement.local_name or device.name or "").startswith("OsmoPocket3")


async def discover() -> list[dict]:
    _, scanner = bleak_types()
    devices = await scanner.discover(timeout=6, return_adv=True)
    return [
        {"address": device.address, "name": advertisement.local_name or device.name, "rssi": advertisement.rssi}
        for device, advertisement in devices.values()
        if is_pocket(device, advertisement)
    ]


class PocketBluetooth:
    """Pair once, wake the camera's AP, and keep the BLE session alive while in use."""

    def __init__(self, address: str, log: Callable[[str], None] = print):
        if not address.strip():
            raise ConfigError("Select the Pocket's Bluetooth address with --ble-address; companion-discover lists it")
        self.address = address
        self.log = log
        self.ssid = ""
        self.password = ""
        self._client = None
        self._paired = False
        self._failure: BaseException | None = None
        self._readers: dict[str, MessageReader] = {}
        self._write_lock = asyncio.Lock()
        self._next_write = 0.0
        self._changed = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._closing = False

    async def _send(self, command_set: int, command_id: int, payload: bytes, receiver: int, sequence: int):
        await self._write(Message(2, receiver, sequence, 0x40, command_set, command_id, payload))

    async def _write(self, message: Message):
        async with self._write_lock:
            # The camera can drop consecutive GATT writes, including request replies.
            delay = self._next_write - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            if self._client is None or not self._client.is_connected:
                raise RuntimeError("Pocket Bluetooth disconnected")
            await self._client.write_gatt_char(DATA, message.encode(), response=False)
            self._next_write = time.monotonic() + 0.12

    def _spawn(self, action):
        task = asyncio.create_task(action)
        self._tasks.add(task)

        def done(finished):
            self._tasks.discard(finished)
            if not finished.cancelled() and finished.exception() is not None:
                self._failure = finished.exception()
                self._changed.set()

        task.add_done_callback(done)

    def _disconnected(self, _client):
        if not self._closing:
            self._failure = RuntimeError("Pocket Bluetooth disconnected")
            self._changed.set()

    def _notification(self, characteristic, data):
        reader = self._readers.setdefault(str(characteristic.uuid), MessageReader())
        try:
            for message in reader.feed(bytes(data)):
                if message.flags & 0xC0 == 0x40:
                    reply = APP_INFO if message.command == (0, 0x81) else message.payload
                    self._spawn(self._write(message.answer(reply, flags=0xC0)))
                if message.command == (7, 0x45) and len(message.payload) >= 2:
                    if message.payload[1] == 1:
                        self._paired = True
                    elif message.payload[1] == 2:
                        self.log("Accept the OSMO connection on the Pocket's screen now.")
                    else:
                        raise RuntimeError(f"Pocket refused pairing (status {message.payload[1]})")
                elif message.command == (7, 0x46):
                    if message.payload[:1] != b"\x01":
                        raise RuntimeError("Pocket pairing was declined or timed out")
                    self._paired = True
                elif message.command in ((7, 7), (7, 0x0E)):
                    payload = message.payload
                    if len(payload) < 2 or not payload[1] or len(payload) < 2 + payload[1] or payload[0] != 0:
                        raise RuntimeError("Pocket did not provide valid Wi-Fi credentials")
                    value = payload[2 : 2 + payload[1]].decode("ascii")
                    if message.command_id == 7:
                        self.ssid = value
                    else:
                        self.password = value
                self._changed.set()
        except Exception as exc:
            self._failure = exc
            self._changed.set()

    async def _wait(self, ready, seconds: float, failure: str):
        try:
            async with asyncio.timeout(seconds):
                while not ready():
                    self.check()
                    self._changed.clear()
                    await self._changed.wait()
        except TimeoutError as exc:
            raise RuntimeError(failure) from exc
        self.check()

    def check(self):
        if self._failure is not None:
            raise RuntimeError(str(self._failure)) from self._failure

    async def __aenter__(self):
        client_class, scanner = bleak_types()
        device = await scanner.find_device_by_filter(
            lambda device, advertisement: device.address.lower() == self.address.lower() and is_pocket(device, advertisement),
            timeout=12,
        )
        if device is None:
            raise RuntimeError("Pocket not found over Bluetooth. Keep it on and close DJI Mimo or another camera controller.")
        self._client = client_class(device, disconnected_callback=self._disconnected)
        try:
            await self._client.connect(timeout=15)
            for characteristic in (CONTROL, DATA):
                await self._client.start_notify(characteristic, self._notification)
            await self._client.write_gatt_char(CONTROL, b"\x01\x00", response=True)
            await self._send(0, 0x2B, b"\x04\x00", 0xF0, 0x802B)
            await asyncio.sleep(0.12)
            await self._send(7, 0x45, PAIR_PAYLOAD, 7, 0x8092)
            await self._wait(lambda: self._paired, 25, "Accept OSMO on the Pocket's screen and connect again")
            await self._send(0x53, 0x10, bytes(4), 0x1C, 0x8053)
            self._spawn(self._keepalive())
            await asyncio.sleep(0.8)
            await self._send(7, 7, b"", 7, 0x8007)
            await self._wait(lambda: bool(self.ssid), 5, "Pocket Wi-Fi network name did not arrive")
            await asyncio.sleep(0.5)
            await self._send(7, 0x0E, b"", 7, 0x800E)
            await self._wait(lambda: bool(self.password), 5, "Pocket Wi-Fi password response did not arrive")
            self.log("Pocket paired; Wi-Fi credentials received without being logged.")
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def _keepalive(self):
        while True:
            await self._send(0, 0x2B, b"\x01\x01", 0xF0, 0x802B)
            await asyncio.sleep(1)

    async def __aexit__(self, *_exc):
        self._closing = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._client is not None and self._client.is_connected:
            await self._client.disconnect()
        self.ssid = self.password = ""
