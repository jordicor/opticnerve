import io
import json
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from opticnerve import alerts
from opticnerve.config import Config

from .helpers import temp_home


class GuardianAlertsTests(unittest.TestCase):
    def test_only_linked_guardian_events_send_once_per_kind_in_ten_minutes(self):
        sent = []
        workers = []

        def telegram(request, *, timeout):
            sent.append(json.loads(request.data))
            return io.BytesIO(b'{"ok":true,"result":{}}')

        def thread(**kwargs):
            worker = threading.Thread(**kwargs)
            workers.append(worker)
            return worker

        with (
            temp_home({alerts.TOKEN: "123:test-token"}),
            patch.object(alerts, "urlopen", side_effect=telegram),
            patch.object(alerts, "threading", SimpleNamespace(Thread=thread)),
        ):
            config = Config.load()
            alerts.notify(config, "noise", "Unlinked", guarding=True)
            with alerts._edit(config.place) as state:
                state.update(chat_id=17, chat="Sam", linked_at=0, kinds={"light": False})
            alerts.notify(config, "light", "Disabled", guarding=True)
            alerts.notify(config, "noise", "Companion", guarding=False)
            alerts.notify(replace(config, place="office"), "stranger", "Other place", guarding=True)
            for worker in workers:
                worker.join(2)
            self.assertEqual(sent, [])
            with patch.object(alerts.time, "time", return_value=1000):
                alerts.notify(config, "noise", "A loud sound.", guarding=True)
                workers[-1].join(2)
                alerts.notify(config, "noise", "Repeated", guarding=True)
                workers[-1].join(2)
                alerts.notify(config, "stranger", "Someone is here.", guarding=True)
                workers[-1].join(2)
            with patch.object(alerts.time, "time", return_value=1600):
                alerts.notify(config, "noise", "Another loud sound.", guarding=True)
                workers[-1].join(2)
            self.assertEqual(
                sent, [{"chat_id": 17, "text": text} for text in ("A loud sound.", "Someone is here.", "Another loud sound.")]
            )
