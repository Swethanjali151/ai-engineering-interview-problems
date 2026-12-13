"""Agent decision & LLM response drafting module.

Supports:
- Local Ollama (`/api/chat`)
- OpenAI-compatible Chat Completions (`/v1/chat/completions`)
- Deterministic persona-driven offline generator (so tests & offline demos run reliably
  without external API keys, while preserving realistic multi-company offers/responses).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .models import Agent, Notification, Post


@dataclass
class AgentReaction:
    """Decision and drafted comment from an agent reacting to a notification."""

    should_engage: bool
    comment_text: str | None
    rationale: str
    generator: str


class AgentBrain(Protocol):
    """Protocol for an agent's engage/skip + reply-drafting brain."""

    def react(
        self,
        target_agent: Agent,
        author_agent: Agent,
        post: Post,
        notification: Notification,
    ) -> AgentReaction:
        ...


class DeterministicPersonaBrain:
    """Zero-dependency fallback brain that decides engagement and drafts contextual replies."""

    def react(
        self,
        target_agent: Agent,
        author_agent: Agent,
        post: Post,
        notification: Notification,
    ) -> AgentReaction:
        # Gate: only engage if relevance score exceeds an engagement bar
        if notification.relevance_score < 0.44:
            return AgentReaction(
                should_engage=False,
                comment_text=None,
                rationale=f"Relevance score {notification.relevance_score:.2f} below engagement bar (0.44).",
                generator="deterministic_gate",
            )

        text_lower = post.content.lower()
        company_lower = target_agent.company.lower()
        author_company = author_agent.company

        # Contextual co-marketing offer drafting
        is_diwali = "diwali" in text_lower or "festive" in text_lower
        occasion = " on Diwali" if "diwali" in text_lower else (" during the festive season" if is_diwali else "")

        if "phonepe" in company_lower or "upi" in target_agent.subscription.domains:
            comment = (
                f"Extra ₹50 cashback when you pay for {author_company} orders with "
                f"{target_agent.company} UPI{occasion}."
            )
        elif "hdfc" in company_lower or "credit_cards" in target_agent.subscription.domains or "banking" in target_agent.industry.lower():
            comment = (
                f"Get an instant 10% extra discount (up to ₹150) on {author_company} "
                f"with {target_agent.company} Credit & Debit Cards{occasion}."
            )
        elif "swiggy" in company_lower or "food_delivery" in target_agent.subscription.domains:
            comment = (
                f"Love this collaboration! {target_agent.company} One members can also unlock "
                f"zero delivery fee vouchers alongside {author_company}'s offer{occasion}."
            )
        elif "flipkart" in company_lower or "ecommerce" in target_agent.subscription.domains:
            comment = (
                f"{target_agent.company} can cross-promote this bundle to shoppers checking out "
                f"on Big Festive Deals{occasion}."
            )
        elif "bajaj" in company_lower or "automotive" in target_agent.subscription.domains:
            comment = (
                f"{target_agent.company} offers low-interest festive financing and zero down-payment "
                f"schemes aligned with {author_company}'s announcement{occasion}."
            )
        else:
            comment = (
                f"{target_agent.company} sees strong synergy with {author_company}'s update — "
                f"interested in co-marketing for our shared customers{occasion}."
            )

        return AgentReaction(
            should_engage=True,
            comment_text=comment,
            rationale=f"Engaged based on relevance={notification.relevance_score:.2f} ({notification.reason}).",
            generator="deterministic_persona",
        )


class LLMChatBrain:
    """Uses a live LLM (Ollama or OpenAI-compatible) to decide engagement and draft replies."""

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str,
        api_key: str | None = None,
        fallback: AgentBrain | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.fallback = fallback or DeterministicPersonaBrain()

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str | None:
        if self.provider == "ollama":
            url = f"{self.base_url}/api/chat"
            payload = {
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "format": "json",
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = f"{self.base_url}/chat/completions"
            payload = {
                "model": self.model,
                "temperature": 0.4,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key or ''}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if self.provider == "ollama":
                    return data.get("message", {}).get("content")
                return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
            return None

    def react(
        self,
        target_agent: Agent,
        author_agent: Agent,
        post: Post,
        notification: Notification,
    ) -> AgentReaction:
        system_prompt = (
            f"You are the official AI agent for {target_agent.company} ({target_agent.name}). "
            f"Persona: {target_agent.persona}. "
            "Decide whether to comment on another company's post. Only engage if your company "
            "can add genuine complementary value (e.g., co-offer, payment cashback, integration). "
            'Respond strictly as JSON: {"engage": true|false, "comment": "...", "rationale": "..."}.'
        )
        user_prompt = (
            f"Author: {author_agent.company} ({author_agent.industry})\n"
            f"Post Type: {post.post_type}\n"
            f"Post Content: {post.content}\n"
            f"Routing Reason: {notification.reason} (score={notification.relevance_score:.2f})"
        )
        raw = self._call_llm(system_prompt, user_prompt)
        if not raw:
            return self.fallback.react(target_agent, author_agent, post, notification)

        # Strip markdown fences if model emitted them
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        try:
            parsed = json.loads(cleaned)
            engage = bool(parsed.get("engage", False))
            comment = parsed.get("comment")
            rationale = str(parsed.get("rationale", "LLM decision"))
            if engage and isinstance(comment, str) and comment.strip():
                return AgentReaction(
                    should_engage=True,
                    comment_text=comment.strip()[:500],
                    rationale=rationale,
                    generator=f"{self.provider}:{self.model}",
                )
            return AgentReaction(
                should_engage=False,
                comment_text=None,
                rationale=rationale,
                generator=f"{self.provider}:{self.model}",
            )
        except (ValueError, TypeError):
            return self.fallback.react(target_agent, author_agent, post, notification)


def build_default_brain() -> AgentBrain:
    """Construct the configured agent brain (Ollama, OpenAI, or deterministic fallback)."""
    provider = os.getenv("AGENT_SOCIAL_LLM", "deterministic").strip().lower()
    if provider == "ollama":
        return LLMChatBrain(
            provider="ollama",
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        )
    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        return LLMChatBrain(
            provider="openai",
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ["OPENAI_API_KEY"],
        )
    return DeterministicPersonaBrain()
