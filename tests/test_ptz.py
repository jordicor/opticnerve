import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opticnerve.config import Config
from opticnerve.ptz import HeadMoving, PtzSession

from .helpers import CAMERA_ENV, temp_home


class PresetTests(unittest.TestCase):
    def test_save_revisit_and_remove_use_the_camera_profile_and_its_returned_token(self):
        with temp_home(CAMERA_ENV):
            head = PtzSession(Config.load(""))
        service = Mock()
        service.create_type.side_effect = lambda operation: SimpleNamespace()
        service.SetPreset.return_value = "camera-token"
        with (
            patch("opticnerve.ptz.get_onvif_services", return_value=(service, SimpleNamespace(token="profile"))),
            patch("opticnerve.ptz.position_space"),
        ):
            token = head.save_preset("Front door")
            service.GetPresets.return_value = [
                SimpleNamespace(token="other", Name=token),
                SimpleNamespace(token=token, Name="Front door"),
            ]
            head.goto_preset(token)
            self.assertEqual(service.GotoPreset.call_args.args[0].PresetToken, token)
            head.remove_preset(token)
            self.assertEqual(vars(service.SetPreset.call_args.args[0]), {"ProfileToken": "profile", "PresetName": "Front door"})
            self.assertEqual(
                vars(service.RemovePreset.call_args.args[0]), {"ProfileToken": "profile", "PresetToken": "camera-token"}
            )
            service.GetStatus.return_value.MoveStatus.PanTilt = "MOVING"
            with self.assertRaises(HeadMoving):
                head.save_preset("Too soon")
            service.SetPreset.assert_called_once()
