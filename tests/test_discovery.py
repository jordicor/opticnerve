import contextlib
import io
import json
import unittest
from unittest.mock import patch

from opticnerve.cli import main
from opticnerve.discovery import (
    MAX_TEXT_CHARS,
    WS_DISCOVERY_ADDRESS,
    WS_DISCOVERY_PORT,
    describe_device,
    discover,
    is_valid_host,
    parse_probe_match,
    probe_message,
)
from opticnerve.errors import ConfigError

from .helpers import temp_home

# Shaped like a Tapo C210 answer: TP-Link's ONVIF service on port 2020 and the "TP-IPC" name scope.
OPTICNERVE_PROBE_MATCH = b"""<?xml version="1.0" encoding="UTF-8"?>
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope"
 xmlns:wsa="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:wsdd="http://schemas.xmlsoap.org/ws/2005/04/discovery"
 xmlns:tdn="http://www.onvif.org/ver10/network/wsdl">
<SOAP-ENV:Header>
<wsa:MessageID>uuid:a1f48ac2-dc8b-11ec-9d64-0242ac120002</wsa:MessageID>
<wsa:RelatesTo>uuid:5f1d3b8c-0000-4000-8000-000000000001</wsa:RelatesTo>
<wsa:To SOAP-ENV:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2004/08/addressing/role/anonymous</wsa:To>
<wsa:Action SOAP-ENV:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/ProbeMatches</wsa:Action>
</SOAP-ENV:Header>
<SOAP-ENV:Body>
<wsdd:ProbeMatches>
<wsdd:ProbeMatch>
<wsa:EndpointReference><wsa:Address>uuid:3fa1fe68-b915-4053-a3e1-5c628b9a1d2e</wsa:Address></wsa:EndpointReference>
<wsdd:Types>tdn:NetworkVideoTransmitter</wsdd:Types>
<wsdd:Scopes>onvif://www.onvif.org/type/NetworkVideoTransmitter onvif://www.onvif.org/Profile/Streaming
 onvif://www.onvif.org/name/TP-IPC onvif://www.onvif.org/hardware/C210 onvif://www.onvif.org/location/ShenZhen</wsdd:Scopes>
<wsdd:XAddrs>http://192.0.2.50:2020/onvif/device_service</wsdd:XAddrs>
<wsdd:MetadataVersion>1</wsdd:MetadataVersion>
</wsdd:ProbeMatch>
</wsdd:ProbeMatches>
</SOAP-ENV:Body>
</SOAP-ENV:Envelope>
"""

OTHER_PROBE_MATCH = b"""<?xml version="1.0" encoding="UTF-8"?>
<env:Envelope xmlns:env="http://www.w3.org/2003/05/soap-envelope"
 xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
<env:Body><d:ProbeMatches><d:ProbeMatch>
<a:EndpointReference><a:Address>urn:uuid:11111111-2222-3333-4444-555555555555</a:Address></a:EndpointReference>
<d:Types>dn:NetworkVideoTransmitter tds:Device</d:Types>
<d:Scopes>onvif://www.onvif.org/name/Garden%20Cam onvif://www.onvif.org/hardware/DS-2CD2042WD
 onvif://www.onvif.org/manufacturer/Acme%20Vision http://example.test/not-onvif/name/ignored</d:Scopes>
<d:XAddrs>http://[fe80::1]/onvif/device_service http://192.0.2.77/onvif/device_service</d:XAddrs>
</d:ProbeMatch></d:ProbeMatches></env:Body>
</env:Envelope>
"""


class ParseProbeMatchTests(unittest.TestCase):
    def test_parses_a_tapo_probe_match(self):
        [device] = parse_probe_match(OPTICNERVE_PROBE_MATCH)
        self.assertEqual(device["host"], "192.0.2.50")
        self.assertEqual(device["port"], 2020)
        self.assertEqual(device["name"], "TP-IPC")
        self.assertEqual(device["hardware"], "C210")
        self.assertEqual(device["location"], "ShenZhen")
        self.assertIsNone(device["manufacturer"])
        self.assertEqual(device["endpoint"], "uuid:3fa1fe68-b915-4053-a3e1-5c628b9a1d2e")
        self.assertEqual(device["types"], ["tdn:NetworkVideoTransmitter"])
        self.assertEqual(device["xaddrs"], ["http://192.0.2.50:2020/onvif/device_service"])
        self.assertTrue(device["likely_tapo"])

    def test_decodes_scopes_prefers_ipv4_and_defaults_the_port(self):
        [device] = parse_probe_match(OTHER_PROBE_MATCH)
        self.assertEqual(device["host"], "192.0.2.77")
        self.assertEqual(device["port"], 80)
        self.assertEqual(device["name"], "Garden Cam")
        self.assertEqual(device["manufacturer"], "Acme Vision")
        self.assertEqual(device["hardware"], "DS-2CD2042WD")
        self.assertFalse(device["likely_tapo"])

    def test_tp_link_branding_marks_tapo_even_on_another_port(self):
        xml = OPTICNERVE_PROBE_MATCH.replace(b":2020/", b":8080/").replace(b"name/TP-IPC", b"name/TP-LINK%20Tapo")
        [device] = parse_probe_match(xml)
        self.assertEqual(device["port"], 8080)
        self.assertEqual(device["name"], "TP-LINK Tapo")
        self.assertTrue(device["likely_tapo"])

    def test_rejects_non_discovery_payloads(self):
        with self.assertRaisesRegex(ValueError, "not valid XML"):
            parse_probe_match(b"hello")
        with self.assertRaisesRegex(ValueError, "no ProbeMatch"):
            parse_probe_match(b"<root><child/></root>")
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_probe_match(b'<!DOCTYPE x [<!ENTITY a "b">]><x>&a;</x>')

    def test_probe_asks_for_network_video_transmitters(self):
        message = probe_message("uuid:test-id").decode("utf-8")
        self.assertIn("<w:MessageID>uuid:test-id</w:MessageID>", message)
        self.assertIn("dn:NetworkVideoTransmitter", message)
        self.assertIn("http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe<", message)

    def test_network_text_is_printable_and_bounded(self):
        xml = OPTICNERVE_PROBE_MATCH.replace(
            b"name/TP-IPC", b"name/%1b%5b2J%1b%5d0%3bpwned%07Cam%0aera%e2%80%aeevil" + b"x" * 500
        ).replace(b"<wsdd:Types>", "<wsdd:Types>a‮b ".encode("utf-8"))
        [device] = parse_probe_match(xml)
        output = describe_device(device) + json.dumps(device, ensure_ascii=False)
        for bad in ("\x1b", "\x07", "\n", "‮"):
            self.assertNotIn(bad, output)
        self.assertTrue(device["name"].startswith("?[2J?]0;pwned?Cam?era?evil"))
        self.assertEqual(len(device["name"]), MAX_TEXT_CHARS)
        self.assertEqual(device["types"][0], "a?b")

    def test_an_unprintable_advertised_host_is_not_used(self):
        xml = OPTICNERVE_PROBE_MATCH.replace(b"http://192.0.2.50:2020", "http://192.0.2.50‮:2020".encode("utf-8"))
        [device] = parse_probe_match(xml)
        self.assertIsNone(device["host"])

    def test_host_validation(self):
        for host in ("192.0.2.10", "camera.local", "tapo-c210", "fe80::1"):
            self.assertTrue(is_valid_host(host), host)
        for host in ("", "rtsp://192.0.2.10", "192.0.2.10:554", "user@192.0.2.10", "a b", "-bad"):
            self.assertFalse(is_valid_host(host), host)


class FakeSocket:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []
        self.options = []
        self.bound = None

    def setsockopt(self, *args):
        self.options.append(args)

    def bind(self, address):
        self.bound = address

    def sendto(self, data, address):
        self.sent.append((data, address))

    def settimeout(self, value):
        self.timeout = value

    def recvfrom(self, size):
        if not self.responses:
            raise TimeoutError
        return self.responses.pop(0)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class DiscoverTests(unittest.TestCase):
    def run_discover(self, responses, **kwargs):
        fake = FakeSocket(responses)
        with patch("opticnerve.discovery.socket.socket", return_value=fake):
            return discover(**kwargs), fake

    def test_dedupes_by_host_lists_tapo_first_and_reports_junk(self):
        responses = [
            (OTHER_PROBE_MATCH, ("192.0.2.77", 3702)),
            (OPTICNERVE_PROBE_MATCH, ("192.0.2.50", 3702)),
            (OPTICNERVE_PROBE_MATCH, ("192.0.2.50", 3702)),
            (b"not xml at all", ("192.0.2.99", 3702)),
        ]
        result, fake = self.run_discover(responses, timeout=0.5)
        self.assertEqual([device["host"] for device in result["devices"]], ["192.0.2.50", "192.0.2.77"])
        self.assertEqual(result["devices"][0]["address"], "192.0.2.50")
        self.assertEqual(len(result["ignored"]), 1)
        self.assertEqual(result["ignored"][0]["from"], "192.0.2.99")
        [(payload, destination)] = fake.sent
        self.assertEqual(destination, (WS_DISCOVERY_ADDRESS, WS_DISCOVERY_PORT))
        self.assertIn(b"NetworkVideoTransmitter", payload)
        self.assertEqual(fake.bound, ("", 0))

    def test_sender_address_fills_in_a_missing_xaddr(self):
        xml = OPTICNERVE_PROBE_MATCH.replace(b"http://192.0.2.50:2020/onvif/device_service", b"")
        result, _fake = self.run_discover([(xml, ("192.0.2.51", 3702))], timeout=0.5)
        self.assertEqual(result["devices"][0]["host"], "192.0.2.51")
        self.assertFalse(result["devices"][0]["host_differs_from_sender"])

    def test_a_device_advertising_another_host_is_flagged(self):
        # A rogue answer could list itself as a Tapo at any host; the wizard sends the credentials there.
        result, _fake = self.run_discover([(OPTICNERVE_PROBE_MATCH, ("192.0.2.66", 3702))], timeout=0.5)
        [device] = result["devices"]
        self.assertEqual((device["host"], device["address"]), ("192.0.2.50", "192.0.2.66"))
        self.assertTrue(device["host_differs_from_sender"])
        self.assertIn("the answer came from 192.0.2.66", describe_device(device))

        result, _fake = self.run_discover([(OPTICNERVE_PROBE_MATCH, ("192.0.2.50", 3702))], timeout=0.5)
        self.assertFalse(result["devices"][0]["host_differs_from_sender"])
        self.assertNotIn("answer came from", describe_device(result["devices"][0]))

    def test_validates_timeout_and_interface(self):
        with self.assertRaises(ConfigError):
            discover(timeout=0)
        with self.assertRaises(ConfigError):
            discover(timeout=120)
        with self.assertRaisesRegex(ConfigError, "--interface"):
            self.run_discover([], timeout=0.5, interface="eth0")

    def test_interface_selects_the_multicast_adapter(self):
        _result, fake = self.run_discover([], timeout=0.5, interface="192.0.2.5")
        self.assertEqual(fake.bound, ("192.0.2.5", 0))
        self.assertTrue(any(len(option) == 3 and option[2] == bytes([192, 0, 2, 5]) for option in fake.options))

    def test_cli_prints_json(self):
        result = {"devices": parse_probe_match(OPTICNERVE_PROBE_MATCH), "ignored": []}
        stdout = io.StringIO()
        with temp_home(), patch("opticnerve.commands.setup.discover", return_value=result) as fake_discover:
            with contextlib.redirect_stdout(stdout):
                exit_code = main(["discover", "--timeout", "1.5", "--json"])
        self.assertEqual(exit_code, 0)
        fake_discover.assert_called_once_with(1.5, None)
        self.assertEqual(json.loads(stdout.getvalue())["devices"][0]["host"], "192.0.2.50")

    def test_cli_explains_what_to_do_when_nothing_answers(self):
        stdout = io.StringIO()
        with temp_home(), patch("opticnerve.commands.setup.discover", return_value={"devices": [], "ignored": []}):
            with contextlib.redirect_stdout(stdout):
                exit_code = main(["discover"])
        self.assertEqual(exit_code, 0)
        self.assertIn("No ONVIF camera answered", stdout.getvalue())
        self.assertIn("--interface", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
