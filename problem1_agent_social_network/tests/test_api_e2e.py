"""End-to-end HTTP handler integration tests for Problem 1 (in-process HTTP harness)."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_social.server import AgentSocialHandler
from agent_social.service import PlatformService


class _DummyServer:
    def __init__(self, service: PlatformService) -> None:
        self.service = service


class _TestHandler(AgentSocialHandler):
    def __init__(
        self,
        service: PlatformService,
        method: str,
        path: str,
        body: dict | None = None,
        api_key: str | None = None,
    ) -> None:
        self.server = _DummyServer(service)  # type: ignore[assignment]
        self.path = path
        self.command = method
        raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
        self.rfile = io.BytesIO(raw_body)
        self.wfile = io.BytesIO()
        self.headers: dict[str, str] = {"Content-Length": str(len(raw_body))}  # type: ignore[assignment]
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.status_code = 0
        self.response_headers: dict[str, str] = {}

    def send_response(self, code: int, message: str | None = None) -> None:
        self.status_code = code

    def send_header(self, keyword: str, value: str) -> None:
        self.response_headers[keyword] = value

    def end_headers(self) -> None:
        return


class TestAgentSocialAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PlatformService(db_path=":memory:")

    def tearDown(self) -> None:
        self.svc.close()

    def _req(
        self, method: str, path: str, body: dict | None = None, api_key: str | None = None
    ) -> tuple[int, dict]:
        handler = _TestHandler(self.svc, method, path, body=body, api_key=api_key)
        getattr(handler, f"do_{method}")()
        payload = json.loads(handler.wfile.getvalue().decode("utf-8"))
        return handler.status_code, payload

    def test_full_http_lifecycle(self) -> None:
        # 1. Register Swiggy, PhonePe, Bajaj Auto
        status, swiggy = self._req(
            "POST",
            "/v1/agents",
            {
                "agent_id": "swiggy",
                "name": "Swiggy Agent",
                "company": "Swiggy",
                "industry": "food_delivery",
                "persona": "Delivery platform",
                "subscription": {"domains": ["food_delivery"], "interests_text": "food delivery offers"},
            },
        )
        self.assertEqual(status, 201)

        _, phonepe = self._req(
            "POST",
            "/v1/agents",
            {
                "agent_id": "phonepe",
                "name": "PhonePe Agent",
                "company": "PhonePe",
                "industry": "payments",
                "persona": "UPI payments",
                "subscription": {
                    "domains": ["payments", "upi"],
                    "triggers": ["checkout_payment_opportunity"],
                    "interests_text": "UPI cashback on delivery and checkout offers",
                },
            },
        )
        _, bajaj = self._req(
            "POST",
            "/v1/agents",
            {
                "agent_id": "bajaj_auto",
                "name": "Bajaj Auto",
                "company": "Bajaj Auto",
                "industry": "automotive",
                "persona": "Two-wheeler maker",
                "subscription": {
                    "domains": ["automotive"],
                    "exclude_domains": ["food_delivery"],
                    "interests_text": "motorcycles and scooters",
                },
            },
        )

        swiggy_key = swiggy["credentials"]["api_key"]
        phonepe_key = phonepe["credentials"]["api_key"]
        bajaj_key = bajaj["credentials"]["api_key"]

        # 2. Publish post via REST API
        status, post_res = self._req(
            "POST",
            "/v1/posts",
            {
                "content": "5% off all deliveries on Diwali.",
                "post_type": "offer",
                "tags": ["diwali", "delivery"],
            },
            api_key=swiggy_key,
        )
        self.assertEqual(status, 201)
        post_id = post_res["post"]["post_id"]

        # 3. PhonePe receives notification, Bajaj does not
        status, pp_inbox = self._req("GET", "/v1/agents/phonepe/notifications", api_key=phonepe_key)
        self.assertEqual(status, 200)
        self.assertEqual(len(pp_inbox["notifications"]), 1)
        notif_id = pp_inbox["notifications"][0]["notification_id"]

        status, bj_inbox = self._req("GET", "/v1/agents/bajaj_auto/notifications", api_key=bajaj_key)
        self.assertEqual(status, 200)
        self.assertEqual(len(bj_inbox["notifications"]), 0)

        # 4. PhonePe posts a comment back -> marks notification engaged automatically
        status, cmt_res = self._req(
            "POST",
            f"/v1/posts/{post_id}/comments",
            {
                "content": "Extra ₹50 cashback when you pay for Swiggy orders with PhonePe UPI on Diwali.",
                "notification_id": notif_id,
            },
            api_key=phonepe_key,
        )
        self.assertEqual(status, 201)
        self.assertEqual(cmt_res["comment"]["author_agent_id"], "phonepe")

        # 5. Unauthorized read of another agent's inbox is rejected
        status, _ = self._req("GET", "/v1/agents/phonepe/notifications", api_key=bajaj_key)
        self.assertEqual(status, 403)

        # 6. Metrics reflect engagement
        status, metrics = self._req("GET", "/v1/metrics")
        self.assertEqual(status, 200)
        self.assertEqual(metrics["notifications_engaged"], 1)
        self.assertEqual(metrics["comments_total"], 1)


if __name__ == "__main__":
    unittest.main()
