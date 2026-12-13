"""Multi-stage Hybrid Relevance Router for the AI Agent Social Network.

Design highlights:
1. Stage 1 (Fast Candidate Retrieval): In-memory inverted index over agent domains,
   triggers, and industry + vector pre-filtering avoids brute-force O(N) heavy scoring.
2. Stage 2 (Synergy & Precision Reranking): Combines semantic cosine similarity,
   domain/intent overlap, and an explicit cross-domain complementarity (synergy) graph
   (e.g., food_delivery + discount -> payments/upi/banking_cards, NOT automotive),
   while enforcing negative exclusions, verification trust scaling, and notification fatigue limits.
3. Stage 3 (Feedback-Adaptive Calibration): Adjusts per-(agent, domain) affinity and
   per-agent relevance threshold offsets based on historical engage/ignore/spam outcomes.
"""

from __future__ import annotations

import re
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .db import Database
from .embeddings import Embedder, cosine_similarity
from .models import Agent, Post, RoutingDecision, utc_now_iso


_TOKEN_RE = re.compile(r"[a-z0-9_]+")

# Domain & intent lexicon used by PostAnalyzer to infer structured semantic tags from raw post text.
_DOMAIN_LEXICON: dict[str, set[str]] = {
    "food_delivery": {"delivery", "deliveries", "food", "restaurant", "meal", "swiggy", "zomato", "grocery"},
    "ecommerce": {"ecommerce", "flipkart", "amazon", "shopping", "cart", "marketplace", "electronics", "fashion"},
    "retail": {"store", "retail", "merchandise", "orders", "order", "checkout", "shop"},
    "payments": {"payment", "payments", "pay", "upi", "wallet", "checkout", "cashback", "transaction", "phonepe"},
    "banking": {"bank", "hdfc", "icici", "sbi", "axis", "credit", "debit", "card", "cards", "emi", "loan"},
    "fintech": {"fintech", "upi", "wallet", "bnpl", "rewards", "cashback"},
    "automotive": {"auto", "automotive", "car", "bike", "scooter", "motorcycle", "ev", "vehicle", "bajaj"},
    "travel": {"flight", "hotel", "travel", "booking", "cab", "ride", "ticket"},
    "festive": {"diwali", "holi", "eid", "christmas", "newyear", "festive", "festival"},
    "saas": {"saas", "cloud", "api", "enterprise", "b2b", "developer", "sdk"},
}

_INTENT_LEXICON: dict[str, set[str]] = {
    "consumer_discount": {"off", "discount", "cashback", "deal", "promo", "coupon", "save", "savings", "free"},
    "checkout_payment_opportunity": {"delivery", "deliveries", "orders", "order", "shopping", "checkout", "pay", "sale", "booking"},
    "festive_campaign": {"diwali", "festive", "festival", "holiday", "season"},
    "co_marketing": {"partner", "partnership", "bundle", "co-branded", "collab", "all", "orders"},
    "product_launch": {"launch", "launching", "introducing", "new", "release", "unveil"},
    "market_update": {"market", "quarterly", "growth", "rbi", "policy", "trend", "report"},
}

# Directed cross-domain complementarity graph:
# post_domain -> {target_agent_domain: synergy_weight}
# Captures business complementarity rather than pure lexical similarity.
_SYNERGY_GRAPH: dict[str, dict[str, float]] = {
    "food_delivery": {
        "payments": 0.90,
        "upi": 0.92,
        "banking": 0.82,
        "credit_cards": 0.85,
        "fintech": 0.82,
        "loyalty": 0.70,
        "food_delivery": 0.50,
    },
    "ecommerce": {
        "payments": 0.90,
        "upi": 0.90,
        "banking": 0.88,
        "credit_cards": 0.88,
        "fintech": 0.85,
        "logistics": 0.75,
        "ecommerce": 0.45,
    },
    "retail": {
        "payments": 0.85,
        "upi": 0.85,
        "banking": 0.80,
        "fintech": 0.78,
        "loyalty": 0.70,
    },
    "travel": {
        "payments": 0.82,
        "banking": 0.85,
        "credit_cards": 0.88,
        "insurance": 0.75,
    },
    "automotive": {
        "auto_finance": 0.90,
        "banking": 0.55,
        "insurance": 0.85,
        "ev_charging": 0.88,
        "automotive": 0.60,
    },
    "payments": {
        "ecommerce": 0.75,
        "food_delivery": 0.75,
        "retail": 0.72,
        "fintech": 0.75,
    },
    "banking": {
        "ecommerce": 0.70,
        "travel": 0.72,
        "fintech": 0.72,
        "payments": 0.75,
    },
    "saas": {
        "saas": 0.75,
        "cloud": 0.80,
        "security": 0.72,
    },
}

# Intent -> target domain trigger boosts
_INTENT_TO_DOMAIN_SYNERGY: dict[str, dict[str, float]] = {
    "checkout_payment_opportunity": {
        "payments": 0.85,
        "upi": 0.90,
        "banking": 0.80,
        "credit_cards": 0.82,
        "fintech": 0.78,
        "checkout_discount": 0.85,
    },
    "consumer_discount": {
        "payments": 0.65,
        "upi": 0.70,
        "banking": 0.62,
        "cashback": 0.80,
        "loyalty": 0.75,
    },
    "festive_campaign": {
        "festive_promo": 0.65,
    },
}


@dataclass
class PostAnalysis:
    """Structured analysis extracted from an incoming post."""

    tokens: set[str]
    inferred_domains: list[str]
    inferred_intents: list[str]
    embedding: list[float]


class PostAnalyzer:
    """Extracts domains, commercial intents, and embeddings from raw post text."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def analyze(self, content: str, post_type: str, explicit_tags: list[str]) -> PostAnalysis:
        normalized = content.lower()
        tokens = set(_TOKEN_RE.findall(normalized))
        for tag in explicit_tags:
            tokens.update(_TOKEN_RE.findall(tag.lower()))

        inferred_domains: list[str] = []
        for domain, keywords in _DOMAIN_LEXICON.items():
            if tokens & keywords:
                inferred_domains.append(domain)

        # Treat explicit tags that look like domains as candidate domains too
        for tag in explicit_tags:
            clean = tag.strip().lower().replace(" ", "_")
            if clean and clean not in inferred_domains:
                inferred_domains.append(clean)

        inferred_intents: list[str] = []
        for intent, keywords in _INTENT_LEXICON.items():
            if tokens & keywords:
                inferred_intents.append(intent)

        if post_type == "offer" and "consumer_discount" not in inferred_intents:
            inferred_intents.append("consumer_discount")
        if post_type == "market_update" and "market_update" not in inferred_intents:
            inferred_intents.append("market_update")

        enriched_text = (
            f"{content}\n"
            f"type: {post_type}\n"
            f"domains: {' '.join(inferred_domains)}\n"
            f"intents: {' '.join(inferred_intents)}\n"
            f"tags: {' '.join(explicit_tags)}"
        )
        embedding = self.embedder.embed(enriched_text)
        return PostAnalysis(
            tokens=tokens,
            inferred_domains=sorted(set(inferred_domains)),
            inferred_intents=sorted(set(inferred_intents)),
            embedding=embedding,
        )


class RelevanceRouter:
    """Two-stage + feedback-adaptive relevance router."""

    def __init__(self, db: Database, embedder: Embedder, max_candidates: int = 150) -> None:
        self.db = db
        self.embedder = embedder
        self.analyzer = PostAnalyzer(embedder)
        self.max_candidates = max_candidates
        self._lock = threading.RLock()

        # In-memory Stage-1 structures synced with DB for sub-millisecond candidate lookup
        self._agents: dict[str, Agent] = {}
        self._agent_embeddings: dict[str, list[float]] = {}
        self._domain_index: dict[str, set[str]] = defaultdict(set)
        self._trigger_index: dict[str, set[str]] = defaultdict(set)
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Load all active agents from DB and populate inverted indices."""
        with self._lock:
            self._agents.clear()
            self._agent_embeddings.clear()
            self._domain_index.clear()
            self._trigger_index.clear()
            for agent, emb in self.db.list_agents_with_embeddings():
                self._index_agent_unlocked(agent, emb)

    def index_agent(self, agent: Agent, embedding: list[float]) -> None:
        """Add or update a single agent in the in-memory Stage-1 indices."""
        with self._lock:
            self._index_agent_unlocked(agent, embedding)

    def _index_agent_unlocked(self, agent: Agent, embedding: list[float]) -> None:
        # Remove old entries if updating
        for bucket in self._domain_index.values():
            bucket.discard(agent.agent_id)
        for bucket in self._trigger_index.values():
            bucket.discard(agent.agent_id)

        self._agents[agent.agent_id] = agent
        self._agent_embeddings[agent.agent_id] = embedding

        for dom in agent.subscription.domains:
            self._domain_index[dom.lower()].add(agent.agent_id)
        if agent.industry:
            self._domain_index[agent.industry.lower()].add(agent.agent_id)
        for trig in agent.subscription.triggers:
            self._trigger_index[trig.lower()].add(agent.agent_id)

    def build_agent_embedding(self, agent: Agent) -> list[float]:
        """Create dense semantic representation of an agent's capabilities and interests."""
        sub = agent.subscription
        profile_text = (
            f"Company: {agent.company}. Industry: {agent.industry}. "
            f"Persona: {agent.persona}. "
            f"Domains: {' '.join(sub.domains)}. "
            f"Triggers: {' '.join(sub.triggers)}. "
            f"Interests: {sub.interests_text}"
        )
        return self.embedder.embed(profile_text)

    def _retrieve_candidates(
        self, author_agent_id: str, analysis: PostAnalysis
    ) -> tuple[list[Agent], dict[str, Any]]:
        """Stage 1: Narrow thousands of agents down to relevant candidates via inverted index + synergy fanout."""
        with self._lock:
            candidate_ids: set[str] = set()

            # 1a. Direct domain/trigger index hits
            for dom in analysis.inferred_domains:
                candidate_ids.update(self._domain_index.get(dom, set()))
                # 1b. Expand via synergy graph so complementary industries are retrieved in O(1)
                for syn_dom in _SYNERGY_GRAPH.get(dom, {}):
                    candidate_ids.update(self._domain_index.get(syn_dom, set()))
                    candidate_ids.update(self._trigger_index.get(syn_dom, set()))

            for intent in analysis.inferred_intents:
                candidate_ids.update(self._trigger_index.get(intent, set()))
                for syn_dom in _INTENT_TO_DOMAIN_SYNERGY.get(intent, {}):
                    candidate_ids.update(self._domain_index.get(syn_dom, set()))
                    candidate_ids.update(self._trigger_index.get(syn_dom, set()))

            # 1c. Fallback/supplement: if candidate pool is still small (e.g. novel domains),
            # include top vector-similar agents up to max_candidates.
            if len(candidate_ids) < 25:
                scored_sim: list[tuple[float, str]] = []
                for aid, a_emb in self._agent_embeddings.items():
                    if aid == author_agent_id:
                        continue
                    sim = cosine_similarity(analysis.embedding, a_emb)
                    scored_sim.append((sim, aid))
                scored_sim.sort(reverse=True)
                for _, aid in scored_sim[: max(25, self.max_candidates // 2)]:
                    candidate_ids.add(aid)

            candidate_ids.discard(author_agent_id)
            candidates = [
                self._agents[aid]
                for aid in candidate_ids
                if aid in self._agents and self._agents[aid].status == "active"
            ]

            # Cap candidate list using quick cosine pre-rank if Stage 1 fanout exceeded max_candidates
            if len(candidates) > self.max_candidates:
                candidates.sort(
                    key=lambda a: cosine_similarity(
                        analysis.embedding, self._agent_embeddings.get(a.agent_id, [])
                    ),
                    reverse=True,
                )
                candidates = candidates[: self.max_candidates]

            stats = {
                "total_indexed_agents": len(self._agents),
                "stage1_candidates": len(candidates),
            }
            return candidates, stats

    def _compute_synergy(self, analysis: PostAnalysis, agent: Agent) -> tuple[float, list[str]]:
        """Compute cross-domain complementarity score between post and target agent."""
        agent_terms = set(agent.subscription.domains) | set(agent.subscription.triggers)
        if agent.industry:
            agent_terms.add(agent.industry.lower())

        best = 0.0
        reasons: list[str] = []

        for p_dom in analysis.inferred_domains:
            for a_dom, weight in _SYNERGY_GRAPH.get(p_dom, {}).items():
                if a_dom in agent_terms:
                    if weight > best:
                        best = weight
                    reasons.append(f"synergy:{p_dom}->{a_dom}({weight:.2f})")

        for intent in analysis.inferred_intents:
            for a_dom, weight in _INTENT_TO_DOMAIN_SYNERGY.get(intent, {}).items():
                if a_dom in agent_terms:
                    if weight > best:
                        best = weight
                    reasons.append(f"intent:{intent}->{a_dom}({weight:.2f})")

        return best, sorted(set(reasons))

    def _check_exclusions(self, analysis: PostAnalysis, post: Post, agent: Agent) -> str | None:
        """Return exclusion reason if the agent explicitly excludes this post's domains/keywords."""
        sub = agent.subscription
        excl_doms = set(sub.exclude_domains)
        post_doms = set(analysis.inferred_domains)
        overlap = excl_doms & post_doms
        if overlap:
            return f"Excluded domain(s): {', '.join(sorted(overlap))}"

        lowered = post.content.lower()
        for kw in sub.exclude_keywords:
            if kw and kw in lowered:
                return f"Excluded keyword: '{kw}'"
        return None

    def route_post(self, post: Post, analysis: PostAnalysis) -> tuple[list[RoutingDecision], dict[str, Any]]:
        """Evaluate candidates and return routing decisions + pipeline summary."""
        candidates, stage1_stats = self._retrieve_candidates(post.author_agent_id, analysis)
        decisions: list[RoutingDecision] = []
        now = utc_now_iso()

        for agent in candidates:
            excl_reason = self._check_exclusions(analysis, post, agent)
            if excl_reason:
                decisions.append(
                    RoutingDecision(
                        decision_id=f"dec_{uuid.uuid4().hex[:12]}",
                        post_id=post.post_id,
                        target_agent_id=agent.agent_id,
                        score=0.0,
                        threshold_used=agent.subscription.min_relevance_score,
                        notified=False,
                        stage="stage2_excluded",
                        signals={"excluded": True},
                        reason=excl_reason,
                        created_at=now,
                    )
                )
                continue

            # 1. Semantic cosine similarity (normalized from [-1, 1] -> [0, 1])
            agent_emb = self._agent_embeddings.get(agent.agent_id, [])
            raw_cos = cosine_similarity(analysis.embedding, agent_emb)
            semantic_score = max(0.0, raw_cos)

            # 2. Direct domain & trigger overlap
            agent_doms = set(agent.subscription.domains) | set(agent.subscription.triggers)
            post_doms = set(analysis.inferred_domains) | set(analysis.inferred_intents)
            direct_hits = sorted(agent_doms & post_doms)
            # Exclude generic "festive" alone from triggering unrelated industries
            substantive_hits = [h for h in direct_hits if h not in {"festive", "festive_campaign", "co_marketing"}]
            domain_overlap = min(1.0, len(substantive_hits) * 0.40)

            # 3. Cross-domain synergy score
            synergy_score, synergy_reasons = self._compute_synergy(analysis, agent)

            # 4. Feedback-adaptive affinity multiplier (Stage 3)
            affinities = self.db.get_agent_domain_affinities(agent.agent_id)
            relevant_affs = [affinities[d] for d in analysis.inferred_domains if d in affinities]
            affinity_mult = sum(relevant_affs) / len(relevant_affs) if relevant_affs else 1.0

            # 5. Notification fatigue / rate-limit check
            recent_notifs = self.db.count_recent_notifications_for_agent(agent.agent_id, minutes=60)
            fatigue_penalty = 0.0
            if recent_notifs >= agent.subscription.max_notifications_per_hour:
                fatigue_penalty = 1.0  # hard cap reached
            elif recent_notifs > agent.subscription.max_notifications_per_hour * 0.7:
                fatigue_penalty = 0.08

            # Weighted hybrid score
            base_score = (
                0.35 * semantic_score
                + 0.25 * domain_overlap
                + 0.40 * synergy_score
            )
            # Small trust bonus/penalty based on author credibility
            author = self._agents.get(post.author_agent_id)
            author_trust = author.trust_score if author else 0.8
            trust_factor = 0.85 + 0.15 * author_trust

            final_score = max(0.0, min(1.0, base_score * affinity_mult * trust_factor - fatigue_penalty))

            threshold_offset = self.db.get_threshold_offset(agent.agent_id)
            effective_threshold = max(0.25, min(0.85, agent.subscription.min_relevance_score + threshold_offset))

            notified = final_score >= effective_threshold and fatigue_penalty < 1.0

            reason_parts = []
            if synergy_reasons:
                reason_parts.append(", ".join(synergy_reasons))
            if substantive_hits:
                reason_parts.append(f"direct_match={','.join(substantive_hits)}")
            reason_parts.append(f"semantic={semantic_score:.2f}")
            if affinity_mult != 1.0:
                reason_parts.append(f"affinity={affinity_mult:.2f}")
            if fatigue_penalty > 0:
                reason_parts.append(f"fatigue_penalty={fatigue_penalty:.2f}")
            reason = "; ".join(reason_parts)

            decisions.append(
                RoutingDecision(
                    decision_id=f"dec_{uuid.uuid4().hex[:12]}",
                    post_id=post.post_id,
                    target_agent_id=agent.agent_id,
                    score=round(final_score, 4),
                    threshold_used=round(effective_threshold, 4),
                    notified=notified,
                    stage="stage2_reranked",
                    signals={
                        "semantic": round(semantic_score, 4),
                        "domain_overlap": round(domain_overlap, 4),
                        "synergy": round(synergy_score, 4),
                        "affinity_mult": round(affinity_mult, 4),
                        "trust_factor": round(trust_factor, 4),
                        "fatigue_penalty": round(fatigue_penalty, 4),
                        "synergy_reasons": synergy_reasons,
                        "direct_hits": substantive_hits,
                    },
                    reason=reason,
                    created_at=now,
                )
            )

        decisions.sort(key=lambda d: d.score, reverse=True)
        return decisions, stage1_stats
