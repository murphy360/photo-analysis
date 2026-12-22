"""Tests for bearer.py. Standard library only: the MCP image runs them as it builds."""

import asyncio
import unittest

from bearer import BearerAuth


async def _inner(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def _call(app, scope):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent[0].get("status"), sent


def _http(headers):
    return {"type": "http", "headers": headers}


class BearerAuthTests(unittest.TestCase):
    def setUp(self):
        self.app = BearerAuth(_inner, "s3cret")

    def test_right_token_passes(self):
        status, _ = _call(self.app, _http([(b"authorization", b"Bearer s3cret")]))
        self.assertEqual(status, 200)

    def test_header_name_is_case_insensitive(self):
        status, _ = _call(self.app, _http([(b"Authorization", b"Bearer s3cret")]))
        self.assertEqual(status, 200)

    def test_no_header_is_refused(self):
        status, sent = _call(self.app, _http([]))
        self.assertEqual(status, 401)
        self.assertIn((b"www-authenticate", b"Bearer"), sent[0]["headers"])

    def test_wrong_token_of_the_same_length_is_refused(self):
        status, _ = _call(self.app, _http([(b"authorization", b"Bearer s3creT")]))
        self.assertEqual(status, 401)

    def test_bare_token_without_scheme_is_refused(self):
        status, _ = _call(self.app, _http([(b"authorization", b"s3cret")]))
        self.assertEqual(status, 401)

    def test_lifespan_passes_through(self):
        seen = []

        async def inner(scope, receive, send):
            seen.append(scope["type"])

        asyncio.run(BearerAuth(inner, "s3cret")({"type": "lifespan"}, None, None))
        self.assertEqual(seen, ["lifespan"])

    def test_empty_token_is_rejected(self):
        with self.assertRaises(ValueError):
            BearerAuth(_inner, "")


if __name__ == "__main__":
    unittest.main()
