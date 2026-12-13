"""Text embedding & similarity utilities with optional Ollama / OpenAI providers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Protocol


_WORD_RE = re.compile(r"[a-z0-9]+")

# Lightweight domain-level synonym expansion so short posts like
# "5% off all deliveries on Diwali" carry semantic bridges without needing an API key.
_SYNONYM_BRIDGES: dict[str, tuple[str, ...]] = {
    "delivery": ("food", "order", "checkout", "logistics", "commerce", "merchant"),
    "deliveries": ("food", "order", "checkout", "logistics", "commerce", "merchant"),
    "off": ("discount", "offer", "deal", "promo", "cashback", "savings", "checkout"),
    "discount": ("offer", "promo", "cashback", "checkout", "payment", "savings"),
    "diwali": ("festive", "festival", "sale", "shopping", "gifting", "promo"),
    "festive": ("festival", "sale", "offer", "shopping", "cashback"),
    "cashback": ("payment", "upi", "wallet", "card", "bank", "rewards"),
    "upi": ("payment", "wallet", "fintech", "checkout", "bank", "cashback"),
    "pay": ("payment", "checkout", "upi", "card", "wallet", "transaction"),
    "card": ("bank", "credit", "debit", "payment", "rewards", "cashback"),
    "emi": ("finance", "loan", "bank", "credit", "vehicle", "purchase"),
    "bike": ("two_wheeler", "scooter", "motorcycle", "automotive", "vehicle"),
    "scooter": ("two_wheeler", "automotive", "mobility", "vehicle"),
    "car": ("automotive", "vehicle", "mobility", "auto_loan"),
    "sale": ("ecommerce", "retail", "shopping", "discount", "checkout", "offer"),
    "grocery": ("food", "quick_commerce", "delivery", "checkout"),
    "swiggy": ("food", "delivery", "checkout", "restaurant", "quick_commerce"),
    "flipkart": ("ecommerce", "retail", "shopping", "checkout", "electronics"),
    "phonepe": ("upi", "payment", "wallet", "fintech", "cashback"),
    "hdfc": ("bank", "credit_card", "debit_card", "payment", "emi", "fintech"),
    "bajaj": ("automotive", "two_wheeler", "motorcycle", "vehicle"),
}


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed(self, text: str) -> list[float]:
        ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length dense vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


class HashedNgramEmbedder:
    """Deterministic, zero-dependency dense embedder combining word, bigram, and char n-grams.

    Uses signed feature hashing (Weinberger et al.) plus domain synonym bridging so
    short commercial texts match semantic capabilities reliably offline.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return vec

        # Unigrams + synonym bridges
        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", 1.2)
            for bridge in _SYNONYM_BRIDGES.get(tok, ()):
                self._add_feature(vec, f"b:{bridge}", 0.55)
            # Subword character 3-grams for morphological robustness (e.g. deliver/delivery)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    self._add_feature(vec, f"c:{tok[i:i+3]}", 0.35)

        # Bigrams
        for i in range(len(tokens) - 1):
            self._add_feature(vec, f"bg:{tokens[i]}_{tokens[i+1]}", 1.0)

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            vec = [x / norm for x in vec]
        return vec


class OllamaEmbedder:
    """Optional local Ollama embedding provider (falls back to HashedNgramEmbedder on error)."""

    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._fallback = HashedNgramEmbedder()

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "prompt": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                emb = body.get("embedding")
                if isinstance(emb, list) and emb:
                    return [float(x) for x in emb]
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            pass
        return self._fallback.embed(text)


class OpenAIEmbedder:
    """Optional OpenAI-compatible embedding provider (falls back to HashedNgramEmbedder on error)."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._fallback = HashedNgramEmbedder()

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                emb = body["data"][0]["embedding"]
                if isinstance(emb, list) and emb:
                    return [float(x) for x in emb]
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
            pass
        return self._fallback.embed(text)


def build_default_embedder() -> Embedder:
    """Select an embedding backend from env vars, defaulting to deterministic offline embeddings."""
    provider = os.getenv("AGENT_SOCIAL_EMBEDDER", "hashed").strip().lower()
    if provider == "ollama":
        return OllamaEmbedder(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        )
    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbedder(
            api_key=os.environ["OPENAI_API_KEY"],
            model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    return HashedNgramEmbedder()
