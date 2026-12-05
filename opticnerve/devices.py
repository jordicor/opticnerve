"""The capabilities of the selected body and its explicit speaker route."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .errors import ConfigError


@dataclass(frozen=True)
class BodyCapabilities:
    name: str
    digital_zoom: bool = False
    tilt_range: tuple[float, float] = (-1.0, 1.0)

    def instructions(self, config: Config) -> str:
        text = f"Your current body is {self.name}: camera, microphone, and pan/tilt head."
        if self.tilt_range != (-1.0, 1.0):
            text += f" Its usable tilt range is {self.tilt_range[0]:.4f} to {self.tilt_range[1]:.4f}."
        if self.digital_zoom:
            text += (
                " Use inspect_detail to take a closer look at something already centered in your view,"
                " especially when asked to inspect details. It uses 1-4x digital zoom and restores the wide view."
                " Digital zoom crops the image; it cannot recover missing detail. Do not identify someone"
                " from a guess: the normal enrollment and recognition rules still apply."
            )
        if config.speaker_camera is not None:
            text += " Your voice comes from a separate Tapo speaker; your eyes, ears, and head remain on this body."
        return text


def capabilities(config: Config) -> BodyCapabilities:
    if config.is_usb_camera:
        from .pocket import TILT_TRAVEL

        return BodyCapabilities("DJI Osmo Pocket 3 over USB", digital_zoom=True, tilt_range=(TILT_TRAVEL[0] / 90, 1.0))
    return BodyCapabilities(f"Tapo {config.camera_model}")


def speaker_config(config: Config) -> Config:
    if config.speaker_camera is None:
        if config.is_usb_camera:
            raise ConfigError(
                "Pocket 3 has no supported speaker output: set speaker_camera to a Tapo profile (empty for primary)"
            )
        return config
    if config.speaker_camera == config.camera_profile:
        raise ConfigError("speaker_camera must name a different body")
    target = Config.load(config.speaker_camera)
    if target.is_usb_camera or target.speaker_camera is not None:
        raise ConfigError("speaker_camera must point directly to a Tapo camera, without another speaker route")
    target.require_camera()
    return target
