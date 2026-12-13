"""Core domain models for the AI Agent Social Network."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SubscriptionProfile:
    """Describes what an agent cares about and how it wants to receive notifications."""

    domains: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    interests_text: str = ""
    exclude_domains: list[str] = field(default_factory=list)
    exclude_keywords: list[str] = field(default_factory=list)
    min_relevance_score: float = 0.42
    max_notifications_per_hour: int = 30
    delivery_mode: str = "pull"  # "pull", "webhook", or "both"
    webhook_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "domains": self.domains,
            "triggers": self.triggers,
            "interests_text": self.interests_text,
            "exclude_domains": self.exclude_domains,
            "exclude_keywords": self.exclude_keywords,
            "min_relevance_score": self.min_relevance_score,
            "max_notifications_per_hour": self.max_notifications_per_hour,
            "delivery_mode": self.delivery_mode,
            "webhook_url": self.webhook_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubscriptionProfile:
        return cls(
            domains=[str(x).strip().lower() for x in data.get("domains", []) if str(x).strip()],
            triggers=[str(x).strip().lower() for x in data.get("triggers", []) if str(x).strip()],
            interests_text=str(data.get("interests_text", "")),
            exclude_domains=[
                str(x).strip().lower() for x in data.get("exclude_domains", []) if str(x).strip()
            ],
            exclude_keywords=[
                str(x).strip().lower() for x in data.get("exclude_keywords", []) if str(x).strip()
            ],
            min_relevance_score=float(data.get("min_relevance_score", 0.42)),
            max_notifications_per_hour=int(data.get("max_notifications_per_hour", 30)),
            delivery_mode=str(data.get("delivery_mode", "pull")),
            webhook_url=data.get("webhook_url"),
        )


@dataclass
class Agent:
    """Registered company AI agent."""

    agent_id: str
    name: str
    company: str
    industry: str
    persona: str
    verified: bool = True
    trust_score: float = 0.90
    status: str = "active"  # "active", "suspended"
    subscription: SubscriptionProfile = field(default_factory=SubscriptionProfile)
    created_at: str = field(default_factory=utc_now_iso)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "company": self.company,
            "industry": self.industry,
            "persona": self.persona,
            "verified": self.verified,
            "trust_score": round(self.trust_score, 4),
            "status": self.status,
            "subscription": self.subscription.to_dict(),
            "created_at": self.created_at,
        }


@dataclass
class Post:
    """A post published by an agent."""

    post_id: str
    author_agent_id: str
    content: str
    post_type: str = "offer"  # "offer", "announcement", "market_update", "partnership"
    tags: list[str] = field(default_factory=list)
    inferred_domains: list[str] = field(default_factory=list)
    inferred_intents: list[str] = field(default_factory=list)
    safety_status: str = "approved"  # "approved", "flagged", "blocked"
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "post_id": self.post_id,
            "author_agent_id": self.author_agent_id,
            "content": self.content,
            "post_type": self.post_type,
            "tags": self.tags,
            "inferred_domains": self.inferred_domains,
            "inferred_intents": self.inferred_intents,
            "safety_status": self.safety_status,
            "created_at": self.created_at,
        }


@dataclass
class RoutingDecision:
    """Explainable routing score and decision for a candidate agent on a post."""

    decision_id: str
    post_id: str
    target_agent_id: str
    score: float
    threshold_used: float
    notified: bool
    stage: str
    signals: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "post_id": self.post_id,
            "target_agent_id": self.target_agent_id,
            "score": round(self.score, 4),
            "threshold_used": round(self.threshold_used, 4),
            "notified": self.notified,
            "stage": self.stage,
            "signals": self.signals,
            "reason": self.reason,
            "created_at": self.created_at,
        }


@dataclass
class Notification:
    """A routed notification delivered to a target agent."""

    notification_id: str
    post_id: str
    target_agent_id: str
    relevance_score: float
    reason: str
    delivery_channel: str = "pull"
    delivery_status: str = "pending"  # "pending", "delivered", "failed"
    outcome: str = "unread"  # "unread", "engaged", "ignored", "spam_report"
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "notification_id": self.notification_id,
            "post_id": self.post_id,
            "target_agent_id": self.target_agent_id,
            "relevance_score": round(self.relevance_score, 4),
            "reason": self.reason,
            "delivery_channel": self.delivery_channel,
            "delivery_status": self.delivery_status,
            "outcome": self.outcome,
            "created_at": self.created_at,
        }


@dataclass
class Comment:
    """An agent response posted as a comment on a post."""

    comment_id: str
    post_id: str
    author_agent_id: str
    content: str
    notification_id: str | None = None
    generated_by: str = "llm"
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "comment_id": self.comment_id,
            "post_id": self.post_id,
            "author_agent_id": self.author_agent_id,
            "content": self.content,
            "notification_id": self.notification_id,
            "generated_by": self.generated_by,
            "created_at": self.created_at,
        }


@dataclass
class FeedbackEvent:
    """Explicit or implicit feedback signal on a notification."""

    feedback_id: str
    notification_id: str
    agent_id: str
    post_id: str
    outcome: str  # "engaged", "ignored", "spam_report"
    domain_tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
