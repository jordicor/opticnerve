"""Optional native Tapo control through the unofficial pytapo library.

pytapo is not affiliated with TP-Link. It is used for things ONVIF does not expose:
privacy mode ("closing the eyes"), the status LED and native detection settings.

Authentication is a single, explicit attempt. New Tapo firmware counts failed logins
towards a temporary lockout, so the bridge never rotates through credential variants.
Most recent firmware needs the "admin" user with the TP-Link cloud password, and some
models also need "Third-Party Compatibility" enabled in the Tapo app.
"""

from __future__ import annotations

from typing import Any, Dict

from .config import NATIVE_AUTH_MODES, Config
from .errors import ConfigError
from .proc import uv_sync_hint
from .security import mask_secret, sanitize

NATIVE_DETECTION_READS = [
    ("motion", "getMotionDetection"),
    ("person", "getPersonDetection"),
    ("vehicle", "getVehicleDetection"),
    ("pet", "getPetDetection"),
    ("linecrossing", "getLinecrossingDetection"),
    ("tamper", "getTamperDetection"),
    ("baby_cry", "getBabyCryDetection"),
    ("bark", "getBarkDetection"),
    ("meow", "getMeowDetection"),
    ("glass_break", "getGlassBreakDetection"),
    ("package", "getPackageDetection"),
]


def native_credentials(config: Config, auth_mode: str) -> Dict[str, str]:
    if auth_mode not in NATIVE_AUTH_MODES:
        raise ConfigError(f"Native auth must be one of: {', '.join(NATIVE_AUTH_MODES)}")
    if auth_mode == "camera":
        return {"user": config.camera_user, "password": config.camera_password}
    if not config.tapo_cloud_password:
        raise ConfigError(f"Native auth '{auth_mode}' needs OPTICNERVE_CLOUD_PASSWORD (your TP-Link account password)")
    if auth_mode == "admin-cloud":
        return {"user": "admin", "password": config.tapo_cloud_password}
    if not config.tapo_cloud_user:
        raise ConfigError("Native auth 'cloud-account' needs OPTICNERVE_CLOUD_USER")
    return {"user": config.tapo_cloud_user, "password": config.tapo_cloud_password}


def native_client(config: Config, auth_mode: str) -> Any:
    if config.is_usb_camera:
        raise ConfigError("This USB body has no Tapo privacy, LED, or native detection controls")
    config.require_camera()
    try:
        from pytapo import Tapo  # type: ignore
    except ImportError as exc:
        raise RuntimeError(f"Missing pytapo. Install the optional extra: {uv_sync_hint('native')}") from exc
    credentials = native_credentials(config, auth_mode)
    try:
        return Tapo(
            config.host,
            credentials["user"],
            credentials["password"],
            cloudPassword=config.tapo_cloud_password,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Tapo native login failed with auth '{auth_mode}': {mask_secret(str(exc))[:300]}. "
            "Check the password, enable 'Third-Party Compatibility' in the Tapo app if your firmware needs it, "
            "and wait a few minutes before retrying: repeated failures lock the camera temporarily."
        ) from exc


def tapo_native_detection_config(config: Config, include_errors: bool, auth_mode: str) -> Dict[str, Any]:
    tapo = native_client(config, auth_mode)
    result: Dict[str, Any] = {
        "camera_profile": config.camera_profile or None,
        "camera_host": config.host,
        "source": "pytapo-unofficial",
        "auth": auth_mode,
        "read_only": True,
        "detections": {},
        "note": "Reads native detection settings only; it does not enable or disable detections.",
    }
    errors: Dict[str, str] = {}
    for detection_name, method_name in NATIVE_DETECTION_READS:
        method = getattr(tapo, method_name, None)
        if method is None:
            errors[detection_name] = f"method not available: {method_name}"
            continue
        try:
            result["detections"][detection_name] = sanitize(method())
        except Exception as exc:
            errors[detection_name] = mask_secret(str(exc))[:500]
    if include_errors:
        result["errors"] = errors
    else:
        result["unsupported_or_errors"] = sorted(errors)
    return result


def native_set_privacy(config: Config, enabled: bool, auth_mode: str) -> Dict[str, Any]:
    """Privacy mode stops video and audio streaming on the camera itself."""
    tapo = native_client(config, auth_mode)
    response = tapo.setPrivacyMode(enabled)
    return {"privacy": enabled, "response": sanitize(response)}


def native_get_privacy(config: Config, auth_mode: str) -> Dict[str, Any]:
    tapo = native_client(config, auth_mode)
    return {"response": sanitize(tapo.getPrivacyMode())}


def native_set_led(config: Config, enabled: bool, auth_mode: str) -> Dict[str, Any]:
    tapo = native_client(config, auth_mode)
    response = tapo.setLEDEnabled(enabled)
    return {"led": enabled, "response": sanitize(response)}
