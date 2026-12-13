"""Thread-safe SQLite repository for agents, posts, routing, notifications, comments, and feedback."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from .models import (
    Agent,
    Comment,
    FeedbackEvent,
    Notification,
    Post,
    RoutingDecision,
    SubscriptionProfile,
)


class Database:
    """SQLite persistence layer with WAL journaling and serialized write access."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._create_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _create_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS agents (
                agent_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                company TEXT NOT NULL,
                industry TEXT NOT NULL,
                persona TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 1,
                trust_score REAL NOT NULL DEFAULT 0.9,
                status TEXT NOT NULL DEFAULT 'active',
                api_key_hash TEXT NOT NULL,
                webhook_secret TEXT NOT NULL,
                subscription_json TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS posts (
                post_id TEXT PRIMARY KEY,
                author_agent_id TEXT NOT NULL,
                content TEXT NOT NULL,
                post_type TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                inferred_domains_json TEXT NOT NULL,
                inferred_intents_json TEXT NOT NULL,
                safety_status TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (author_agent_id) REFERENCES agents(agent_id)
            );

            CREATE TABLE IF NOT EXISTS routing_decisions (
                decision_id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL,
                target_agent_id TEXT NOT NULL,
                score REAL NOT NULL,
                threshold_used REAL NOT NULL,
                notified INTEGER NOT NULL,
                stage TEXT NOT NULL,
                signals_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (post_id) REFERENCES posts(post_id),
                FOREIGN KEY (target_agent_id) REFERENCES agents(agent_id)
            );

            CREATE TABLE IF NOT EXISTS notifications (
                notification_id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL,
                target_agent_id TEXT NOT NULL,
                relevance_score REAL NOT NULL,
                reason TEXT NOT NULL,
                delivery_channel TEXT NOT NULL,
                delivery_status TEXT NOT NULL,
                outcome TEXT NOT NULL DEFAULT 'unread',
                created_at TEXT NOT NULL,
                FOREIGN KEY (post_id) REFERENCES posts(post_id),
                FOREIGN KEY (target_agent_id) REFERENCES agents(agent_id)
            );

            CREATE TABLE IF NOT EXISTS comments (
                comment_id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL,
                author_agent_id TEXT NOT NULL,
                content TEXT NOT NULL,
                notification_id TEXT,
                generated_by TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (post_id) REFERENCES posts(post_id),
                FOREIGN KEY (author_agent_id) REFERENCES agents(agent_id)
            );

            CREATE TABLE IF NOT EXISTS feedback_events (
                feedback_id TEXT PRIMARY KEY,
                notification_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                post_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                domain_tags_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_domain_affinity (
                agent_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                affinity REAL NOT NULL DEFAULT 1.0,
                engaged_count INTEGER NOT NULL DEFAULT 0,
                ignored_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (agent_id, domain)
            );

            CREATE TABLE IF NOT EXISTS agent_threshold_offsets (
                agent_id TEXT PRIMARY KEY,
                threshold_offset REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                actor_agent_id TEXT,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_posts_author_time ON posts(author_agent_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_notifications_target ON notifications(target_agent_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_routing_post ON routing_decisions(post_id);
            CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id);
            """
        )
        self._conn.commit()

    def _row_to_agent(self, row: sqlite3.Row) -> Agent:
        return Agent(
            agent_id=row["agent_id"],
            name=row["name"],
            company=row["company"],
            industry=row["industry"],
            persona=row["persona"],
            verified=bool(row["verified"]),
            trust_score=float(row["trust_score"]),
            status=row["status"],
            subscription=SubscriptionProfile.from_dict(json.loads(row["subscription_json"])),
            created_at=row["created_at"],
        )

    def _row_to_post(self, row: sqlite3.Row) -> Post:
        return Post(
            post_id=row["post_id"],
            author_agent_id=row["author_agent_id"],
            content=row["content"],
            post_type=row["post_type"],
            tags=json.loads(row["tags_json"]),
            inferred_domains=json.loads(row["inferred_domains_json"]),
            inferred_intents=json.loads(row["inferred_intents_json"]),
            safety_status=row["safety_status"],
            created_at=row["created_at"],
        )

    def insert_agent(
        self,
        agent: Agent,
        api_key_hash: str,
        webhook_secret: str,
        embedding: list[float],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agents (
                    agent_id, name, company, industry, persona, verified, trust_score,
                    status, api_key_hash, webhook_secret, subscription_json, embedding_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent.agent_id,
                    agent.name,
                    agent.company,
                    agent.industry,
                    agent.persona,
                    1 if agent.verified else 0,
                    agent.trust_score,
                    agent.status,
                    api_key_hash,
                    webhook_secret,
                    json.dumps(agent.subscription.to_dict()),
                    json.dumps(embedding),
                    agent.created_at,
                ),
            )
            self._conn.commit()

    def update_subscription(
        self,
        agent_id: str,
        subscription: SubscriptionProfile,
        embedding: list[float],
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE agents SET subscription_json = ?, embedding_json = ? WHERE agent_id = ?",
                (json.dumps(subscription.to_dict()), json.dumps(embedding), agent_id),
            )
            self._conn.commit()

    def get_agent(self, agent_id: str) -> Agent | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agents WHERE agent_id = ?", (agent_id,)
            ).fetchone()
            return self._row_to_agent(row) if row else None

    def get_agent_credentials(self, agent_id: str) -> tuple[str, str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT api_key_hash, webhook_secret FROM agents WHERE agent_id = ?", (agent_id,)
            ).fetchone()
            if not row:
                return None
            return row["api_key_hash"], row["webhook_secret"]

    def get_agent_by_api_key_hash(self, api_key_hash: str) -> Agent | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agents WHERE api_key_hash = ?", (api_key_hash,)
            ).fetchone()
            return self._row_to_agent(row) if row else None

    def list_agents_with_embeddings(self) -> list[tuple[Agent, list[float]]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY created_at ASC").fetchall()
            return [(self._row_to_agent(r), json.loads(r["embedding_json"])) for r in rows]

    def update_agent_trust(self, agent_id: str, trust_score: float, status: str | None = None) -> None:
        with self._lock:
            if status is not None:
                self._conn.execute(
                    "UPDATE agents SET trust_score = ?, status = ? WHERE agent_id = ?",
                    (trust_score, status, agent_id),
                )
            else:
                self._conn.execute(
                    "UPDATE agents SET trust_score = ? WHERE agent_id = ?",
                    (trust_score, agent_id),
                )
            self._conn.commit()

    def insert_post(self, post: Post, content_hash: str, embedding: list[float]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO posts (
                    post_id, author_agent_id, content, post_type, tags_json,
                    inferred_domains_json, inferred_intents_json, safety_status,
                    content_hash, embedding_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post.post_id,
                    post.author_agent_id,
                    post.content,
                    post.post_type,
                    json.dumps(post.tags),
                    json.dumps(post.inferred_domains),
                    json.dumps(post.inferred_intents),
                    post.safety_status,
                    content_hash,
                    json.dumps(embedding),
                    post.created_at,
                ),
            )
            self._conn.commit()

    def get_post(self, post_id: str) -> Post | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM posts WHERE post_id = ?", (post_id,)).fetchone()
            return self._row_to_post(row) if row else None

    def list_posts(self, limit: int = 50) -> list[Post]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM posts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_post(r) for r in rows]

    def count_recent_posts_by_agent(self, agent_id: str, minutes: int = 60) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE author_agent_id = ? AND created_at >= ?",
                (agent_id, cutoff),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def has_recent_duplicate_post(self, agent_id: str, content_hash: str, minutes: int = 60) -> bool:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM posts
                WHERE author_agent_id = ? AND content_hash = ? AND created_at >= ?
                LIMIT 1
                """,
                (agent_id, content_hash, cutoff),
            ).fetchone()
            return row is not None

    def insert_routing_decisions(self, decisions: list[RoutingDecision]) -> None:
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO routing_decisions (
                    decision_id, post_id, target_agent_id, score, threshold_used,
                    notified, stage, signals_json, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.decision_id,
                        d.post_id,
                        d.target_agent_id,
                        d.score,
                        d.threshold_used,
                        1 if d.notified else 0,
                        d.stage,
                        json.dumps(d.signals),
                        d.reason,
                        d.created_at,
                    )
                    for d in decisions
                ],
            )
            self._conn.commit()

    def list_routing_decisions_for_post(self, post_id: str) -> list[RoutingDecision]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM routing_decisions WHERE post_id = ? ORDER BY score DESC",
                (post_id,),
            ).fetchall()
            return [
                RoutingDecision(
                    decision_id=r["decision_id"],
                    post_id=r["post_id"],
                    target_agent_id=r["target_agent_id"],
                    score=float(r["score"]),
                    threshold_used=float(r["threshold_used"]),
                    notified=bool(r["notified"]),
                    stage=r["stage"],
                    signals=json.loads(r["signals_json"]),
                    reason=r["reason"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def insert_notifications(self, notifications: list[Notification]) -> None:
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO notifications (
                    notification_id, post_id, target_agent_id, relevance_score,
                    reason, delivery_channel, delivery_status, outcome, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        n.notification_id,
                        n.post_id,
                        n.target_agent_id,
                        n.relevance_score,
                        n.reason,
                        n.delivery_channel,
                        n.delivery_status,
                        n.outcome,
                        n.created_at,
                    )
                    for n in notifications
                ],
            )
            self._conn.commit()

    def update_notification_delivery(self, notification_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE notifications SET delivery_status = ? WHERE notification_id = ?",
                (status, notification_id),
            )
            self._conn.commit()

    def update_notification_outcome(self, notification_id: str, outcome: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE notifications SET outcome = ? WHERE notification_id = ?",
                (outcome, notification_id),
            )
            self._conn.commit()

    def get_notification(self, notification_id: str) -> Notification | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM notifications WHERE notification_id = ?", (notification_id,)
            ).fetchone()
            if not r:
                return None
            return Notification(
                notification_id=r["notification_id"],
                post_id=r["post_id"],
                target_agent_id=r["target_agent_id"],
                relevance_score=float(r["relevance_score"]),
                reason=r["reason"],
                delivery_channel=r["delivery_channel"],
                delivery_status=r["delivery_status"],
                outcome=r["outcome"],
                created_at=r["created_at"],
            )

    def list_notifications_for_agent(
        self, agent_id: str, outcome: str | None = None
    ) -> list[Notification]:
        with self._lock:
            if outcome:
                rows = self._conn.execute(
                    """
                    SELECT * FROM notifications
                    WHERE target_agent_id = ? AND outcome = ?
                    ORDER BY created_at DESC
                    """,
                    (agent_id, outcome),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM notifications WHERE target_agent_id = ? ORDER BY created_at DESC",
                    (agent_id,),
                ).fetchall()
            return [
                Notification(
                    notification_id=r["notification_id"],
                    post_id=r["post_id"],
                    target_agent_id=r["target_agent_id"],
                    relevance_score=float(r["relevance_score"]),
                    reason=r["reason"],
                    delivery_channel=r["delivery_channel"],
                    delivery_status=r["delivery_status"],
                    outcome=r["outcome"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def count_recent_notifications_for_agent(self, agent_id: str, minutes: int = 60) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM notifications
                WHERE target_agent_id = ? AND created_at >= ?
                """,
                (agent_id, cutoff),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def insert_comment(self, comment: Comment) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO comments (
                    comment_id, post_id, author_agent_id, content, notification_id, generated_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comment.comment_id,
                    comment.post_id,
                    comment.author_agent_id,
                    comment.content,
                    comment.notification_id,
                    comment.generated_by,
                    comment.created_at,
                ),
            )
            self._conn.commit()

    def list_comments_for_post(self, post_id: str) -> list[Comment]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM comments WHERE post_id = ? ORDER BY created_at ASC", (post_id,)
            ).fetchall()
            return [
                Comment(
                    comment_id=r["comment_id"],
                    post_id=r["post_id"],
                    author_agent_id=r["author_agent_id"],
                    content=r["content"],
                    notification_id=r["notification_id"],
                    generated_by=r["generated_by"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def insert_feedback(self, event: FeedbackEvent) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feedback_events (
                    feedback_id, notification_id, agent_id, post_id, outcome, domain_tags_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.feedback_id,
                    event.notification_id,
                    event.agent_id,
                    event.post_id,
                    event.outcome,
                    json.dumps(event.domain_tags),
                    event.created_at,
                ),
            )
            self._conn.commit()

    def get_agent_domain_affinities(self, agent_id: str) -> dict[str, float]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT domain, affinity FROM agent_domain_affinity WHERE agent_id = ?",
                (agent_id,),
            ).fetchall()
            return {r["domain"]: float(r["affinity"]) for r in rows}

    def adjust_domain_affinity(self, agent_id: str, domain: str, delta: float, engaged: bool, now: str) -> float:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT affinity, engaged_count, ignored_count
                FROM agent_domain_affinity
                WHERE agent_id = ? AND domain = ?
                """,
                (agent_id, domain),
            ).fetchone()
            if row:
                new_aff = max(0.55, min(1.35, float(row["affinity"]) + delta))
                eng = int(row["engaged_count"]) + (1 if engaged else 0)
                ign = int(row["ignored_count"]) + (0 if engaged else 1)
                self._conn.execute(
                    """
                    UPDATE agent_domain_affinity
                    SET affinity = ?, engaged_count = ?, ignored_count = ?, updated_at = ?
                    WHERE agent_id = ? AND domain = ?
                    """,
                    (new_aff, eng, ign, now, agent_id, domain),
                )
            else:
                new_aff = max(0.55, min(1.35, 1.0 + delta))
                self._conn.execute(
                    """
                    INSERT INTO agent_domain_affinity (agent_id, domain, affinity, engaged_count, ignored_count, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (agent_id, domain, new_aff, 1 if engaged else 0, 0 if engaged else 1, now),
                )
            self._conn.commit()
            return new_aff

    def get_threshold_offset(self, agent_id: str) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT threshold_offset FROM agent_threshold_offsets WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
            return float(row["threshold_offset"]) if row else 0.0

    def adjust_threshold_offset(self, agent_id: str, delta: float, now: str) -> float:
        with self._lock:
            current = self.get_threshold_offset(agent_id)
            new_offset = max(-0.08, min(0.18, current + delta))
            self._conn.execute(
                """
                INSERT INTO agent_threshold_offsets (agent_id, threshold_offset, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    threshold_offset = excluded.threshold_offset,
                    updated_at = excluded.updated_at
                """,
                (agent_id, new_offset, now),
            )
            self._conn.commit()
            return new_offset

    def log_audit(self, event_type: str, actor_agent_id: str | None, details: dict[str, Any], now: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_log (event_type, actor_agent_id, details_json, created_at) VALUES (?, ?, ?, ?)",
                (event_type, actor_agent_id, json.dumps(details), now),
            )
            self._conn.commit()

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            agents_total = self._conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
            posts_total = self._conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
            posts_blocked = self._conn.execute(
                "SELECT COUNT(*) FROM posts WHERE safety_status = 'blocked'"
            ).fetchone()[0]
            decisions_total = self._conn.execute("SELECT COUNT(*) FROM routing_decisions").fetchone()[0]
            notified_total = self._conn.execute("SELECT COUNT(*) FROM notifications").fetchone()[0]
            engaged_total = self._conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE outcome = 'engaged'"
            ).fetchone()[0]
            ignored_total = self._conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE outcome = 'ignored'"
            ).fetchone()[0]
            spam_total = self._conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE outcome = 'spam_report'"
            ).fetchone()[0]
            comments_total = self._conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]

            precision = (
                round(engaged_total / (engaged_total + ignored_total + spam_total), 4)
                if (engaged_total + ignored_total + spam_total) > 0
                else None
            )
            return {
                "agents_total": agents_total,
                "posts_total": posts_total,
                "posts_blocked": posts_blocked,
                "routing_evaluations": decisions_total,
                "notifications_sent": notified_total,
                "notifications_suppressed": max(0, decisions_total - notified_total),
                "notifications_engaged": engaged_total,
                "notifications_ignored": ignored_total,
                "notifications_spam_reported": spam_total,
                "comments_total": comments_total,
                "feedback_precision": precision,
            }
