"""Startup warmups must remain optional and must not run inference."""
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main, openrouter


class WarmupTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(main, "validate_settings"))
        self.enterContext(patch.object(main, "flush"))
        self.engine = self.enterContext(patch.object(main, "engine"))
        self.search = self.enterContext(patch.object(main, "search_client"))
        self.close_search = self.enterContext(patch.object(main, "close_search_client"))
        self.terms = self.enterContext(patch.object(main, "vietnamese_terms"))
        self.enterContext(patch.dict(os.environ, OPENROUTER_API_KEY="stub",
                                     OPENROUTER_BASE_URL="https://provider.invalid/api/v1"))

    def test_lifespan_warms_once_reuses_transport_and_releases_resources(self):
        # Use the real SDK over a stubbed HTTP transport.
        with (patch.object(openrouter.DefaultHttpxClient, "head", autospec=True) as head,
              patch.object(openrouter.DefaultHttpxClient, "send", side_effect=AssertionError) as send):
            with TestClient(main.app) as api:
                self.assertEqual(api.get("/health/live").status_code, 200)
                self.terms.assert_called_once()
                self.engine.connect.assert_called_once()
                self.engine.connect.return_value.__enter__.return_value.execute.assert_called_once()
                self.search.assert_called_once()
                head.assert_called_once()
                transport, endpoint = head.call_args.args
                self.assertEqual(endpoint, "https://provider.invalid/api/v1")
                self.assertFalse(head.call_args.kwargs["follow_redirects"])
                for timeout in (0.25, 30):
                    with openrouter.openrouter_client(
                        self.fail, api_key="stub", base_url=endpoint, timeout=timeout, max_retries=0,
                    ) as client:
                        self.assertIs(client._client, transport)
                        self.assertEqual(client.timeout, timeout)
                    self.assertFalse(transport.is_closed)
                send.assert_not_called()
            self.assertTrue(transport.is_closed)
            self.close_search.assert_called_once()
            self.engine.dispose.assert_called_once()

    def test_each_failure_is_isolated_and_does_not_log_private_details(self):
        for operation in (self.terms, self.engine.connect, self.search):
            operation.side_effect = RuntimeError("private detail")
        with (patch.object(openrouter.DefaultHttpxClient, "head", side_effect=OSError("private detail")) as head,
              patch.object(main, "event") as event, TestClient(main.app) as api):
            self.assertEqual(api.get("/health/live").status_code, 200)
            head.assert_called_once()
            self.assertEqual(event.call_count, 4)
            self.assertNotIn("private detail", str(event.call_args_list))
            self.assertIsNone(openrouter._client)

    def test_missing_key_skips_http(self):
        with (patch.dict(os.environ, OPENROUTER_API_KEY=""),
              patch.object(openrouter, "DefaultHttpxClient") as http, TestClient(main.app)):
            http.assert_not_called()

    def test_invalid_settings_still_prevent_startup(self):
        main.validate_settings.side_effect = RuntimeError("invalid settings")
        with self.assertRaisesRegex(RuntimeError, "invalid settings"), TestClient(main.app):
            self.fail("API admitted traffic")
        self.terms.assert_not_called()
