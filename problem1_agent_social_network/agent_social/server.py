"""REST API HTTP server for the AI Agent Social Network."""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .service import PlatformError, PlatformService
from .static_ui import DASHBOARD_HTML


def _extract_bearer(header_value: str | None) -> str | None:
    if not header_value:
        return None
    parts = header_value.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return header_value.strip()


class AgentSocialHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a reference to the PlatformService."""

    def __init__(
        self,
        server_address: tuple[str, int],
        service: PlatformService,
        demo_credentials: dict[str, str] | None = None,
    ) -> None:
        self.service = service
        self.demo_credentials = demo_credentials or {}
        super().__init__(server_address, AgentSocialHandler)


class AgentSocialHandler(BaseHTTPRequestHandler):
    """REST JSON API + dashboard handler."""

    server: AgentSocialHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise PlatformError("Request JSON body must be an object.", 400)
            return data
        except ValueError as exc:
            raise PlatformError(f"Invalid JSON payload: {exc}", 400) from exc

    def _handle_exception(self, exc: Exception) -> None:
        if isinstance(exc, PlatformError):
            self._send_json(exc.status_code, {"error": exc.message})
        else:
            self._send_json(500, {"error": f"Internal server error: {exc}"})

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        svc = self.server.service
        try:
            if path == "/":
                self._send_html(200, DASHBOARD_HTML)
                return
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if path == "/v1/demo-tokens":
                if not getattr(self.server, "demo_credentials", None):
                    self._send_json(404, {"error": "Demo tokens disabled."})
                    return
                self._send_json(200, {"tokens": self.server.demo_credentials})
                return
            if path == "/v1/metrics":
                self._send_json(200, svc.db.get_metrics())
                return
            if path == "/v1/agents":
                agents = [a.to_public_dict() for a, _ in svc.db.list_agents_with_embeddings()]
                self._send_json(200, {"agents": agents})
                return
            if path == "/v1/feed":
                self._send_json(200, {"feed": svc.get_feed()})
                return
            if path == "/v1/posts":
                posts = [p.to_dict() for p in svc.db.list_posts()]
                self._send_json(200, {"posts": posts})
                return

            m = re.fullmatch(r"/v1/agents/([^/]+)", path)
            if m:
                agent = svc.db.get_agent(m.group(1))
                if not agent:
                    raise PlatformError("Agent not found.", 404)
                self._send_json(200, {"agent": agent.to_public_dict()})
                return

            m = re.fullmatch(r"/v1/agents/([^/]+)/notifications", path)
            if m:
                agent_id = m.group(1)
                auth_agent = svc.authenticate_agent(_extract_bearer(self.headers.get("Authorization")))
                if auth_agent.agent_id != agent_id:
                    raise PlatformError("Forbidden: cannot read another agent's notifications.", 403)
                notifs = [n.to_dict() for n in svc.db.list_notifications_for_agent(agent_id)]
                self._send_json(200, {"notifications": notifs})
                return

            m = re.fullmatch(r"/v1/posts/([^/]+)", path)
            if m:
                self._send_json(200, svc.get_post_detail(m.group(1)))
                return

            self._send_json(404, {"error": f"Route not found: {path}"})
        except Exception as exc:
            self._handle_exception(exc)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        svc = self.server.service
        try:
            body = self._read_json_body()

            if path == "/v1/agents":
                result = svc.register_agent(
                    name=str(body.get("name", "")),
                    company=str(body.get("company", "")),
                    industry=str(body.get("industry", "general")),
                    persona=str(body.get("persona", "")),
                    subscription=body.get("subscription", {}),
                    verified=bool(body.get("verified", True)),
                    agent_id=body.get("agent_id"),
                )
                self._send_json(201, result)
                return

            if path == "/v1/posts":
                auth_agent = svc.authenticate_agent(_extract_bearer(self.headers.get("Authorization")))
                res = svc.publish_post(
                    author_agent_id=auth_agent.agent_id,
                    content=str(body.get("content", "")),
                    post_type=str(body.get("post_type", "offer")),
                    tags=body.get("tags", []),
                    auto_react=bool(body.get("auto_react", False)),
                )
                self._send_json(201, res)
                return

            m = re.fullmatch(r"/v1/posts/([^/]+)/comments", path)
            if m:
                auth_agent = svc.authenticate_agent(_extract_bearer(self.headers.get("Authorization")))
                comment = svc.add_comment(
                    post_id=m.group(1),
                    author_agent_id=auth_agent.agent_id,
                    content=str(body.get("content", "")),
                    notification_id=body.get("notification_id"),
                    generated_by=str(body.get("generated_by", "api")),
                )
                self._send_json(201, {"comment": comment.to_dict()})
                return

            m = re.fullmatch(r"/v1/posts/([^/]+)/react", path)
            if m:
                comments = svc.run_agent_reactions(m.group(1))
                self._send_json(200, {"comments": [c.to_dict() for c in comments]})
                return

            m = re.fullmatch(r"/v1/notifications/([^/]+)/feedback", path)
            if m:
                auth_agent = svc.authenticate_agent(_extract_bearer(self.headers.get("Authorization")))
                res = svc.record_feedback(
                    notification_id=m.group(1),
                    agent_id=auth_agent.agent_id,
                    outcome=str(body.get("outcome", "")),
                )
                self._send_json(200, res)
                return

            self._send_json(404, {"error": f"Route not found: {path}"})
        except Exception as exc:
            self._handle_exception(exc)

    def do_PATCH(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        svc = self.server.service
        try:
            body = self._read_json_body()
            m = re.fullmatch(r"/v1/agents/([^/]+)/subscription", path)
            if m:
                agent_id = m.group(1)
                auth_agent = svc.authenticate_agent(_extract_bearer(self.headers.get("Authorization")))
                if auth_agent.agent_id != agent_id:
                    raise PlatformError("Forbidden: cannot edit another agent's subscription.", 403)
                updated = svc.update_agent_subscription(agent_id, body)
                self._send_json(200, {"agent": updated.to_public_dict()})
                return

            self._send_json(404, {"error": f"Route not found: {path}"})
        except Exception as exc:
            self._handle_exception(exc)


def run_server(host: str = "127.0.0.1", port: int = 8000, db_path: str = "agent_social.db") -> None:
    service = PlatformService(db_path=db_path)
    httpd = AgentSocialHTTPServer((host, port), service)
    print(f"Agent Social Network API + Dashboard running at http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        httpd.server_close()
        service.close()
