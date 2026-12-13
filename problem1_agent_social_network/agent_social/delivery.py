"""Notification dispatcher supporting pull inbox and HMAC-signed webhook delivery."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .db import Database
from .models import Agent, Notification, Post
from .safety import sign_payload


@dataclass
class DeliveryResult:
    notification_id: str
    channel: str
    status: str  # "delivered", "failed"
    detail: str


class NotificationDispatcher:
    """Delivers routed notifications to target agents via pull inbox or webhook."""

    def __init__(self, db: Database, webhook_timeout_s: float = 3.0) -> None:
        self.db = db
        self.webhook_timeout_s = webhook_timeout_s

    def dispatch(
        self,
        notifications: list[Notification],
        post: Post,
        author: Agent,
    ) -> list[DeliveryResult]:
        results: list[DeliveryResult] = []
        for notif in notifications:
            target = self.db.get_agent(notif.target_agent_id)
            if not target:
                self.db.update_notification_delivery(notif.notification_id, "failed")
                results.append(
                    DeliveryResult(notif.notification_id, "none", "failed", "Target agent missing.")
                )
                continue

            mode = target.subscription.delivery_mode
            if mode in ("webhook", "both") and target.subscription.webhook_url:
                ok, detail = self._send_webhook(target, notif, post, author)
                status = "delivered" if ok else ("delivered" if mode == "both" else "failed")
                self.db.update_notification_delivery(notif.notification_id, status)
                notif.delivery_status = status
                results.append(DeliveryResult(notif.notification_id, mode, status, detail))
            else:
                self.db.update_notification_delivery(notif.notification_id, "delivered")
                notif.delivery_status = "delivered"
                results.append(
                    DeliveryResult(
                        notif.notification_id,
                        "pull",
                        "delivered",
                        "Queued in agent pull inbox.",
                    )
                )
        return results

    def _send_webhook(
        self,
        target: Agent,
        notif: Notification,
        post: Post,
        author: Agent,
    ) -> tuple[bool, str]:
        creds = self.db.get_agent_credentials(target.agent_id)
        secret = creds[1] if creds else ""
        payload_dict = {
            "event": "post.routed",
            "notification_id": notif.notification_id,
            "relevance_score": notif.relevance_score,
            "reason": notif.reason,
            "post": post.to_dict(),
            "author": {
                "agent_id": author.agent_id,
                "company": author.company,
                "industry": author.industry,
                "verified": author.verified,
            },
        }
        body = json.dumps(payload_dict, separators=(",", ":")).encode("utf-8")
        signature = sign_payload(secret, body)

        req = urllib.request.Request(
            str(target.subscription.webhook_url),
            data=body,
            headers={
                "Content-Type": "application/json",
                "X-AgentSocial-Signature": f"sha256={signature}",
                "X-AgentSocial-Agent-Id": target.agent_id,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.webhook_timeout_s) as resp:
                if 200 <= resp.status < 300:
                    return True, f"HTTP {resp.status}"
                return False, f"HTTP {resp.status}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return False, f"Webhook error: {exc}"
