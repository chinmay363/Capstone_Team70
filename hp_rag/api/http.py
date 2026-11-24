"""Small stdlib HTTP adapter; routes contain no business/security logic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from hp_rag.api.service import FrontendApiService, PromptInjectionBlockedError
from hp_rag.exceptions import AuthenticationError, AuthorizationDeniedError, ConfigurationError, HPRAGError, PrivacyBudgetExhaustedError, ResourceNotFoundError
import traceback

@dataclass(frozen=True, slots=True)
class ApiRequest:
    method: str
    path: str
    headers: Mapping[str, str]
    body: Mapping[str, object] | None = None
    query: Mapping[str, str] | None = None


@dataclass(frozen=True, slots=True)
class ApiResponse:
    status: int
    body: Mapping[str, object] | list[Mapping[str, object]]


class FrontendHttpApplication:
    """Translate the allow-listed frontend API contract to application services."""

    def __init__(self, service: FrontendApiService) -> None:
        self._service = service

    def handle(self, request: ApiRequest) -> ApiResponse:
        try:
            return self._handle(request)
        except AuthenticationError:
            return ApiResponse(401, {"error": "Authentication is required."})
        except AuthorizationDeniedError:
            return ApiResponse(403, {"error": "This operation is not authorized."})
        except ResourceNotFoundError:
            return ApiResponse(404, {"error": "The requested resource was not found."})
        except ConfigurationError as exc:
            return ApiResponse(400, {"error": str(exc)})
        except PromptInjectionBlockedError as exc:
            return ApiResponse(422, {"error": str(exc)})
        except PrivacyBudgetExhaustedError:
            # Not an outage: the dataset's DP budget is spent until it is reset.
            return ApiResponse(429, {"error": "The privacy budget for this dataset is used up."})
        except HPRAGError:
            traceback.print_exc()
            return ApiResponse(503, {"error": "The protected service is currently unavailable."})
        except Exception:
            return ApiResponse(500, {"error": "The request could not be completed safely."})

    def _handle(self, request: ApiRequest) -> ApiResponse:
        payload = dict(request.body or {})
        path = request.path.rstrip("/") or "/"
        if request.method == "GET" and path == "/health":
            status = self._service.readiness()
            return ApiResponse(200 if status["status"] == "READY" else 503, status)
        if request.method == "POST" and path == "/auth/login":
            return ApiResponse(200, self._service.login(self._text(payload, "user_id"), self._text(payload, "password")))
        credential = self._credential(request.headers)
        if request.method == "GET" and path == "/auth/me":
            return ApiResponse(200, self._service.profile(credential))
        if request.method == "POST" and path == "/query":
            return ApiResponse(200, self._service.query(credential, payload))
        if request.method == "GET" and path == "/admin/documents":
            return ApiResponse(200, self._service.list_documents(credential, self._query_text(request, payload, "dataset"), self._query_optional(request, payload, "request_id")))
        if request.method == "POST" and path == "/admin/documents":
            return ApiResponse(201, self._service.ingest_document(credential, payload))
        if request.method == "PATCH" and path.startswith("/admin/documents/"):
            payload["document_id"] = unquote(path.split("/", 3)[3])
            return ApiResponse(200, self._service.ingest_document(credential, payload, update=True))
        if request.method == "DELETE" and path.startswith("/admin/documents/"):
            return ApiResponse(200, self._service.delete_document(credential, self._text(payload, "dataset"), unquote(path.split("/", 3)[3]), self._text(payload, "reason"), self._query_optional(request, payload, "request_id")))
        if request.method == "GET" and path.startswith("/admin/deletions/"):
            return ApiResponse(200, self._service.deletion_status(credential, self._query_text(request, payload, "dataset"), unquote(path.split("/", 3)[3])))
        if request.method == "GET" and path == "/admin/monitoring":
            return ApiResponse(200, self._service.monitoring(credential, self._query_text(request, payload, "dataset"), self._query_optional(request, payload, "request_id")))
        if request.method == "GET" and path == "/admin/audit":
            return ApiResponse(200, self._service.audit_events(credential, self._query_text(request, payload, "dataset"), self._query_optional(request, payload, "request_id")))
        if request.method == "GET" and path == "/admin/users":
            return ApiResponse(200, self._service.list_users(credential, self._query_text(request, payload, "dataset"), self._query_optional(request, payload, "request_id")))
        if request.method in {"POST", "PATCH"} and path == "/admin/users":
            return ApiResponse(200, self._service.upsert_user(credential, self._text(payload, "dataset"), payload))
        if request.method == "GET" and path == "/admin/policies":
            return ApiResponse(200, self._service.policy_summaries(credential, self._query_text(request, payload, "dataset"), self._query_optional(request, payload, "request_id")))
        if request.method == "GET" and path == "/admin/key-lifecycle":
            return ApiResponse(200, self._service.key_lifecycle_summary(credential, self._query_text(request, payload, "dataset"), self._query_optional(request, payload, "request_id")))
        return ApiResponse(404, {"error": "The requested API route does not exist."})

    @staticmethod
    def _credential(headers: Mapping[str, str]) -> str:
        value = headers.get("authorization") or headers.get("Authorization")
        if not isinstance(value, str) or not value.startswith("Bearer ") or not value[7:].strip():
            raise AuthenticationError("Bearer authentication is required.")
        return value[7:].strip()

    @staticmethod
    def _text(payload: Mapping[str, object], name: str) -> str:
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"{name} is required.")
        return value.strip()

    @staticmethod
    def _query_text(request: ApiRequest, payload: Mapping[str, object], name: str) -> str:
        return FrontendHttpApplication._query_optional(request, payload, name) or (_ for _ in ()).throw(ConfigurationError(f"{name} is required."))

    @staticmethod
    def _query_optional(request: ApiRequest, payload: Mapping[str, object], name: str) -> str | None:
        value = (request.query or {}).get(name, payload.get(name))
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"{name} is invalid.")
        return value.strip()

    @staticmethod
    def json(response: ApiResponse) -> bytes:
        return json.dumps(response.body, separators=(",", ":")).encode("utf-8")


def make_http_handler(application: FrontendHttpApplication):
    """Return an adapter for an explicitly composed backend application."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self): self._respond()
        def do_POST(self): self._respond()
        def do_PATCH(self): self._respond()
        def do_DELETE(self): self._respond()
        def log_message(self, format, *args): return  # no request bodies or tokens in logs
        def _respond(self):
            parsed = urlsplit(self.path)
            length = int(self.headers.get("content-length", "0"))
            try:
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(body, dict):
                    body = {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = {}
            query = {key: values[-1] for key, values in parse_qs(parsed.query).items() if values}
            response = application.handle(ApiRequest(self.command, parsed.path.removeprefix("/api"), dict(self.headers), body, query))
            encoded = application.json(response)
            self.send_response(response.status); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(encoded))); self.end_headers(); self.wfile.write(encoded)
    return Handler


def serve(application: FrontendHttpApplication, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Build, but do not implicitly start, a local HTTP server."""
    return ThreadingHTTPServer((host, port), make_http_handler(application))
