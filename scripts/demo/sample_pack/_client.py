"""Tiny stdlib HTTP client for the local HP-RAG API (sample pack helpers)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request


class BackendHTTPError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class Backend:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._token: str | None = None

    def login(self, user_id: str, password: str) -> dict:
        result = self.post("/auth/login", {"user_id": user_id, "password": password}, authenticated=False)
        self._token = result["access_token"]
        return result

    def post(self, path: str, body: dict, authenticated: bool = True) -> dict:
        headers = {"Content-Type": "application/json"}
        if authenticated and self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        request = urllib.request.Request(self._base + path, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return json.loads(response.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as error:
            try:
                message = json.loads(error.read().decode("utf-8")).get("error", "")
            except Exception:
                message = error.reason
            raise BackendHTTPError(error.code, str(message)) from None
