"""Browser authorization preflight for split static/API hosting."""
import unittest

from fastapi.testclient import TestClient
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI

from app.main import app


class CorsTest(unittest.TestCase):
    def test_api_registers_explicit_cors_without_cookie_credentials(self):
        middleware = next(item for item in app.user_middleware if item.cls is CORSMiddleware)
        self.assertNotIn("*", middleware.kwargs["allow_origins"])
        self.assertFalse(middleware.kwargs.get("allow_credentials", False))
        probe = FastAPI()
        probe.add_middleware(CORSMiddleware, **{**middleware.kwargs, "allow_origins": ["https://frontend.example"]})
        client = TestClient(probe)
        headers = {"Origin": "https://frontend.example", "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "authorization,content-type"}
        response = client.options("/sessions", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "https://frontend.example")
        denied = client.options("/sessions", headers={**headers, "Origin": "https://unknown.example"})
        self.assertEqual(denied.status_code, 400)
        self.assertNotIn("access-control-allow-origin", denied.headers)
