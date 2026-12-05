import asyncio
import json
import unittest
from typing import Any, Dict, List, Optional, Tuple

from opticnerve.upload_limit import BodySizeLimit, body_size_error

LIMIT = 1000


class InnerApp:
    """Records whether the request reached the endpoint; it never reads the body itself."""

    def __init__(self):
        self.called = False

    async def __call__(self, scope, receive, send):
        self.called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


def run(method: str, headers: List[Tuple[bytes, bytes]]) -> Tuple[InnerApp, Dict[str, Any], int]:
    inner = InnerApp()
    sent: List[Dict[str, Any]] = []
    reads: List[int] = []

    async def receive():
        reads.append(1)
        return {"type": "http.request", "body": b"x" * 10, "more_body": True}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": method, "path": "/v1/audio/transcriptions", "headers": headers}
    asyncio.run(BodySizeLimit(inner, max_bytes=LIMIT)(scope, receive, send))
    start = sent[0]
    body: Optional[bytes] = sent[1].get("body") if len(sent) > 1 else None
    return inner, {"status": start["status"], "headers": dict(start["headers"]), "body": body}, len(reads)


class BodySizeErrorTests(unittest.TestCase):
    def test_accepts_a_declared_length_within_the_limit(self):
        self.assertIsNone(body_size_error([(b"content-length", b"1000")], LIMIT))
        self.assertIsNone(body_size_error([(b"Content-Length", b"0")], LIMIT))

    def test_refuses_a_larger_declared_length(self):
        self.assertEqual(body_size_error([(b"content-length", b"1001")], LIMIT)[0], 413)

    def test_requires_a_length(self):
        self.assertEqual(body_size_error([(b"content-type", b"multipart/form-data")], LIMIT)[0], 411)
        self.assertEqual(body_size_error([(b"transfer-encoding", b"chunked"), (b"content-length", b"10")], LIMIT)[0], 411)

    def test_refuses_an_invalid_length(self):
        for headers in (
            [(b"content-length", b"-1")],
            [(b"content-length", b"12abc")],
            [(b"content-length", b"")],
            [(b"content-length", b"10"), (b"content-length", b"2000")],
        ):
            with self.subTest(headers=headers):
                self.assertEqual(body_size_error(headers, LIMIT)[0], 400)


class BodySizeLimitTests(unittest.TestCase):
    def test_oversized_upload_is_refused_without_reading_the_body(self):
        inner, response, reads = run("POST", [(b"content-length", str(LIMIT + 1).encode())])
        self.assertFalse(inner.called)
        self.assertEqual(reads, 0)
        self.assertEqual(response["status"], 413)
        self.assertEqual(response["headers"][b"connection"], b"close")
        self.assertIn("larger than 1000 bytes", json.loads(response["body"])["detail"])

    def test_chunked_upload_is_refused(self):
        inner, response, reads = run("POST", [(b"transfer-encoding", b"chunked")])
        self.assertFalse(inner.called)
        self.assertEqual((response["status"], reads), (411, 0))

    def test_upload_within_the_limit_reaches_the_endpoint(self):
        inner, response, _ = run("POST", [(b"content-length", b"500")])
        self.assertTrue(inner.called)
        self.assertEqual(response["status"], 200)

    def test_requests_without_a_body_pass(self):
        inner, response, _ = run("GET", [])
        self.assertTrue(inner.called)
        self.assertEqual(response["status"], 200)


if __name__ == "__main__":
    unittest.main()
