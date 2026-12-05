"""Pocket 3 named status properties shared by zoom and camera settings."""

import struct

TOPICS = ("cam_lens_state", "cam_video_param_v2", "cam_image_effect", "cam_expo_param", "cam_sensor_aspect_ratio")
MIN_LENGTHS = dict(zip(TOPICS, (16, 2, 6, 22, 1)))


def subscribe(topic: str) -> bytes:
    name = topic.encode("ascii")
    return (
        b"\x02\x02\0\0"
        + struct.pack("<I", 0x6A00 + TOPICS.index(topic))
        + b"\0\0\0"
        + struct.pack("<HH", len(name) + 6, len(name))
        + name
        + b"\0" * 4
    )


def status_topic(payload: bytes):
    if len(payload) < 23 or payload[:4] != b"\x02\x06\0\0":
        return None
    length = int.from_bytes(payload[13:15], "little")
    name = payload[15 : 15 + length]
    names = {topic.encode("ascii"): topic for topic in TOPICS}
    if name not in names:
        return None
    start = 23 + length
    size = int.from_bytes(payload[start - 2 : start], "little")
    if len(payload) != start + size or int.from_bytes(payload[11:13], "little") != len(payload) - 13:
        raise RuntimeError("Pocket returned an incomplete camera status property")
    topic, data = names[name], payload[start:]
    if len(data) < MIN_LENGTHS[topic]:
        raise RuntimeError("Pocket returned an incomplete camera property value")
    return topic, data
