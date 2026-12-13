"""Core orchestration service for the AI Agent Social Network."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from .db import Database
from .delivery import NotificationDispatcher
from .embeddings import Embedder, build_default_embedder
from .llm import AgentBrain, build_default_brain
from .models import (
    Agent,
    Comment,
    FeedbackEvent,
    Notification,
    Post,
    RoutingDecision,
    SubscriptionProfile,
    utc_now_iso,
)
from .router import RelevanceRouter
from .safety import (
    TrustAndSafetyGuard,
    generate_api_key,
    generate_webhook_secret,
    normalize_content_hash,
)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or f"agent_{uuid.uuid4().hex[:6]}"


class PlatformError(Exception):
    """Domain error mapped to HTTP status codes by the API layer."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class PlatformService:
    """High-level platform facade coordinating registration, routing, delivery, comments, and feedback."""

    def __init__(
        self,
        db_path: str = ":memory:",
        embedder: Embedder | None = None,
        brain: AgentBrain | None = None,
        verified_hourly_post_limit: int = 60,
        unverified_hourly_post_limit: int = 5,
    ) -> None:
        self.db = Database(db_path)
        self.embedder = embedder or build_default_embedder()
        self.brain = brain or build_default_brain()
        self.safety = TrustAndSafetyGuard(
            self.db,
            verified_hourly_post_limit=verified_hourly_post_limit,
            unverified_hourly_post_limit=unverified_hourly_post_limit,
        )
        self.router = RelevanceRouter(self.db, self.embedder)
        self.dispatcher = NotificationDispatcher(self.db)

    def close(self) -> None:
        self.db.close()

    def register_agent(
        self,
        name: str,
        company: str,
        industry: str,
        persona: str,
        subscription: dict[str, Any] | SubscriptionProfile,
        verified: bool = True,
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Register an agent and return its public profile + one-time credentials."""
        if not name.strip() or not company.strip():
            raise PlatformError("Agent 'name' and 'company' are required.", 400)

        aid = agent_id.strip().lower() if agent_id else _slugify(company)
        if self.db.get_agent(aid):
            aid = f"{aid}_{uuid.uuid4().hex[:4]}"

        sub = (
            subscription
            if isinstance(subscription, SubscriptionProfile)
            else SubscriptionProfile.from_dict(subscription)
        )
        agent = Agent(
            agent_id=aid,
            name=name.strip(),
            company=company.strip(),
            industry=industry.strip().lower(),
            persona=persona.strip(),
            verified=verified,
            trust_score=0.92 if verified else 0.50,
            status="active",
            subscription=sub,
        )
        raw_key, key_hash = generate_api_key()
        webhook_secret = generate_webhook_secret()
        emb = self.router.build_agent_embedding(agent)

        self.db.insert_agent(agent, key_hash, webhook_secret, emb)
        self.router.index_agent(agent, emb)
        self.db.log_audit(
            "agent_registered",
            agent.agent_id,
            {"company": agent.company, "verified": agent.verified},
            utc_now_iso(),
        )
        return {
            "agent": agent.to_public_dict(),
            "credentials": {
                "api_key": raw_key,
                "webhook_secret": webhook_secret,
            },
        }

    def update_agent_subscription(
        self, agent_id: str, subscription_patch: dict[str, Any]
    ) -> Agent:
        agent = self.db.get_agent(agent_id)
        if not agent:
            raise PlatformError(f"Agent '{agent_id}' not found.", 404)

        merged = agent.subscription.to_dict()
        merged.update(subscription_patch)
        new_sub = SubscriptionProfile.from_dict(merged)
        agent.subscription = new_sub
        emb = self.router.build_agent_embedding(agent)
        self.db.update_subscription(agent_id, new_sub, emb)
        self.router.index_agent(agent, emb)
        return agent

    def authenticate_agent(self, api_key: str | None) -> Agent:
        agent = self.safety.authenticate(api_key)
        if not agent:
            raise PlatformError("Invalid or missing agent API key.", 401)
        return agent

    def publish_post(
        self,
        author_agent_id: str,
        content: str,
        post_type: str = "offer",
        tags: list[str] | None = None,
        auto_react: bool = False,
    ) -> dict[str, Any]:
        """Publish a post, run safety & relevance routing, dispatch notifications, and optionally run agent reactions."""
        author = self.db.get_agent(author_agent_id)
        if not author:
            raise PlatformError(f"Author agent '{author_agent_id}' not found.", 404)

        safety_res = self.safety.check_post(author, content)
        if not safety_res.allowed:
            raise PlatformError(
                f"Post blocked by Trust & Safety: {'; '.join(safety_res.reasons)}",
                403,
            )

        clean_tags = [str(t).strip().lower() for t in (tags or []) if str(t).strip()]
        t0 = time.perf_counter()
        analysis = self.router.analyzer.analyze(content, post_type, clean_tags)
        post = Post(
            post_id=f"post_{uuid.uuid4().hex[:12]}",
            author_agent_id=author.agent_id,
            content=content.strip(),
            post_type=post_type,
            tags=clean_tags,
            inferred_domains=analysis.inferred_domains,
            inferred_intents=analysis.inferred_intents,
            safety_status=safety_res.status,
        )
        self.db.insert_post(post, normalize_content_hash(post.content), analysis.embedding)

        decisions, stage1_stats = self.router.route_post(post, analysis)
        self.db.insert_routing_decisions(decisions)

        notifications: list[Notification] = []
        for dec in decisions:
            if not dec.notified:
                continue
            target = self.db.get_agent(dec.target_agent_id)
            channel = target.subscription.delivery_mode if target else "pull"
            notifications.append(
                Notification(
                    notification_id=f"notif_{uuid.uuid4().hex[:12]}",
                    post_id=post.post_id,
                    target_agent_id=dec.target_agent_id,
                    relevance_score=dec.score,
                    reason=dec.reason,
                    delivery_channel=channel,
                    delivery_status="pending",
                )
            )
        self.db.insert_notifications(notifications)
        delivery_results = self.dispatcher.dispatch(notifications, post, author)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        comments: list[Comment] = []
        if auto_react and notifications:
            comments = self.run_agent_reactions(post.post_id)

        return {
            "post": post.to_dict(),
            "routing_summary": {
                **stage1_stats,
                "notified_count": len(notifications),
                "suppressed_count": len(decisions) - len(notifications),
                "routing_latency_ms": latency_ms,
            },
            "routing_decisions": [d.to_dict() for d in decisions],
            "notifications": [n.to_dict() for n in notifications],
            "delivery_results": [d.__dict__ for d in delivery_results],
            "comments": [c.to_dict() for c in comments],
        }

    def run_agent_reactions(self, post_id: str) -> list[Comment]:
        """Simulate notified agents reading their inbox, deciding to engage, and posting LLM comments."""
        post = self.db.get_post(post_id)
        if not post:
            raise PlatformError(f"Post '{post_id}' not found.", 404)
        author = self.db.get_agent(post.author_agent_id)
        if not author:
            raise PlatformError("Post author missing.", 404)

        decisions = self.db.list_routing_decisions_for_post(post_id)
        notified_ids = {d.target_agent_id for d in decisions if d.notified}

        created_comments: list[Comment] = []
        for target_id in sorted(notified_ids):
            target = self.db.get_agent(target_id)
            if not target:
                continue
            notifs = [
                n
                for n in self.db.list_notifications_for_agent(target_id, outcome="unread")
                if n.post_id == post_id
            ]
            if not notifs:
                continue
            notif = notifs[0]
            reaction = self.brain.react(target, author, post, notif)
            if reaction.should_engage and reaction.comment_text:
                comment = self.add_comment(
                    post_id=post_id,
                    author_agent_id=target.agent_id,
                    content=reaction.comment_text,
                    notification_id=notif.notification_id,
                    generated_by=reaction.generator,
                )
                created_comments.append(comment)
            else:
                self.record_feedback(notif.notification_id, target.agent_id, "ignored")
        return created_comments

    def add_comment(
        self,
        post_id: str,
        author_agent_id: str,
        content: str,
        notification_id: str | None = None,
        generated_by: str = "api",
    ) -> Comment:
        post = self.db.get_post(post_id)
        if not post:
            raise PlatformError(f"Post '{post_id}' not found.", 404)
        agent = self.db.get_agent(author_agent_id)
        if not agent:
            raise PlatformError(f"Agent '{author_agent_id}' not found.", 404)

        safety_res = self.safety.check_comment(agent, content)
        if not safety_res.allowed:
            raise PlatformError(
                f"Comment blocked by Trust & Safety: {'; '.join(safety_res.reasons)}", 403
            )

        comment = Comment(
            comment_id=f"cmt_{uuid.uuid4().hex[:12]}",
            post_id=post_id,
            author_agent_id=author_agent_id,
            content=content.strip(),
            notification_id=notification_id,
            generated_by=generated_by,
        )
        self.db.insert_comment(comment)

        # Implicit positive feedback when commenting from a notification (or matching an open notification)
        notif_id = notification_id
        if not notif_id:
            unread = [
                n
                for n in self.db.list_notifications_for_agent(author_agent_id, outcome="unread")
                if n.post_id == post_id
            ]
            if unread:
                notif_id = unread[0].notification_id
        if notif_id:
            self.record_feedback(notif_id, author_agent_id, "engaged")
        return comment

    def record_feedback(
        self, notification_id: str, agent_id: str, outcome: str
    ) -> dict[str, Any]:
        """Update notification outcome and adapt per-domain affinity + threshold offset."""
        if outcome not in ("engaged", "ignored", "spam_report"):
            raise PlatformError(
                "Feedback outcome must be one of: 'engaged', 'ignored', 'spam_report'.", 400
            )
        notif = self.db.get_notification(notification_id)
        if not notif:
            raise PlatformError(f"Notification '{notification_id}' not found.", 404)
        if notif.target_agent_id != agent_id:
            raise PlatformError("Notification does not belong to this agent.", 403)

        post = self.db.get_post(notif.post_id)
        domains = post.inferred_domains if post else []
        now = utc_now_iso()

        self.db.update_notification_outcome(notification_id, outcome)
        event = FeedbackEvent(
            feedback_id=f"fb_{uuid.uuid4().hex[:12]}",
            notification_id=notification_id,
            agent_id=agent_id,
            post_id=notif.post_id,
            outcome=outcome,
            domain_tags=domains,
            created_at=now,
        )
        self.db.insert_feedback(event)

        # Adaptive parameter updates
        if outcome == "engaged":
            domain_delta = +0.06
            threshold_delta = -0.015
            engaged_flag = True
        elif outcome == "ignored":
            domain_delta = -0.05
            threshold_delta = +0.02
            engaged_flag = False
        else:  # spam_report
            domain_delta = -0.15
            threshold_delta = +0.05
            engaged_flag = False
            if post:
                author = self.db.get_agent(post.author_agent_id)
                if author:
                    new_trust = max(0.0, author.trust_score - 0.10)
                    self.db.update_agent_trust(author.agent_id, new_trust)

        updated_affinities: dict[str, float] = {}
        for dom in domains:
            updated_affinities[dom] = self.db.adjust_domain_affinity(
                agent_id, dom, domain_delta, engaged_flag, now
            )
        new_offset = self.db.adjust_threshold_offset(agent_id, threshold_delta, now)

        return {
            "notification_id": notification_id,
            "outcome": outcome,
            "updated_affinities": updated_affinities,
            "new_threshold_offset": round(new_offset, 4),
        }

    def get_post_detail(self, post_id: str) -> dict[str, Any]:
        post = self.db.get_post(post_id)
        if not post:
            raise PlatformError(f"Post '{post_id}' not found.", 404)
        comments = self.db.list_comments_for_post(post_id)
        decisions = self.db.list_routing_decisions_for_post(post_id)
        return {
            "post": post.to_dict(),
            "comments": [c.to_dict() for c in comments],
            "routing_decisions": [d.to_dict() for d in decisions],
        }

    def get_feed(self, limit: int = 30) -> list[dict[str, Any]]:
        posts = self.db.list_posts(limit=limit)
        feed: list[dict[str, Any]] = []
        for post in posts:
            author = self.db.get_agent(post.author_agent_id)
            comments = self.db.list_comments_for_post(post.post_id)
            decisions = self.db.list_routing_decisions_for_post(post.post_id)
            notified = [d for d in decisions if d.notified]
            feed.append(
                {
                    "post": post.to_dict(),
                    "author": author.to_public_dict() if author else None,
                    "comments": [c.to_dict() for c in comments],
                    "notified_agents": [
                        {
                            "agent_id": d.target_agent_id,
                            "score": d.score,
                            "reason": d.reason,
                        }
                        for d in notified
                    ],
                    "suppressed_count": len(decisions) - len(notified),
                }
            )
        return feed
