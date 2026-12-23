import hashlib
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx

from app.config import get_settings
from app.ingestion.storage import source_file, store_source


class StorageAdapterTest(unittest.TestCase):
    def test_private_upload_download_and_temporary_file_cleanup(self):
        pdf = b"%PDF-1.7\nsynthetic-law-fixture"
        seen = []
        def remote(request):
            seen.append(request)
            self.assertEqual(request.headers["apikey"], "server-test-secret")
            return httpx.Response(201) if request.method == "POST" else httpx.Response(200, content=pdf)
        actual_client = httpx.Client
        transport = httpx.MockTransport(remote)
        settings = replace(get_settings(), storage_backend="supabase", supabase_url="https://project.test")
        with tempfile.TemporaryDirectory() as folder, patch("app.ingestion.storage.get_settings", return_value=settings), patch.dict(os.environ, {"SUPABASE_SECRET_KEY": "server-test-secret"}), patch("app.ingestion.storage.httpx.Client", side_effect=lambda **kwargs: actual_client(transport=transport, **kwargs)):
            path = Path(folder)/"fixture.pdf"
            path.write_bytes(pdf)
            key = store_source(path, uuid4(), hashlib.sha256(pdf).hexdigest())
            self.assertTrue(key.startswith("sources/"))
            with source_file(SimpleNamespace(source_object_key=key)) as downloaded:
                self.assertEqual(downloaded.read_bytes(), pdf)
            self.assertFalse(downloaded.exists())
            self.assertEqual(seen[0].read(), pdf)

    def test_remote_download_is_bounded_even_if_content_length_is_missing(self):
        actual_client = httpx.Client
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"x"*200))
        settings = replace(get_settings(), storage_backend="supabase", supabase_url="https://project.test")
        with patch("app.ingestion.storage.get_settings", return_value=settings), patch.dict(os.environ, {"SUPABASE_SECRET_KEY": "server-test-secret", "MAX_PDF_UPLOAD_BYTES": "100"}), patch("app.ingestion.storage.httpx.Client", side_effect=lambda **kwargs: actual_client(transport=transport, **kwargs)):
            with self.assertRaisesRegex(ValueError, "stored_source_too_large"):
                with source_file(SimpleNamespace(source_object_key="sources/fixture/test.pdf")):
                    self.fail("Oversized source must not be exposed to parsing")

    def test_object_key_traversal_is_rejected_before_network(self):
        settings = replace(get_settings(), storage_backend="supabase", supabase_url="https://project.test")
        with patch("app.ingestion.storage.get_settings", return_value=settings), patch.dict(os.environ, {"SUPABASE_SECRET_KEY": "server-test-secret"}):
            with self.assertRaisesRegex(ValueError, "invalid_object_key"):
                with source_file(SimpleNamespace(source_object_key="sources/../../private.pdf")):
                    self.fail("Unsafe key accepted")
