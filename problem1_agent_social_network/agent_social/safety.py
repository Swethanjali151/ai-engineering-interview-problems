"""Trust & Safety controls: authentication, HMAC signing, content moderation, and rate limits."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

from .db import Database
from .models import Agent, utc_now_iso


_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt\s*[:=]", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(api\s+key|secret|credentials)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]

_SCAM_OR_ABUSE_PATTERNS = [
    re.compile(r"(send|transfer)\s+\$?\d+\s+(crypto|btc|usdt|eth)\s+to\s+claim", re.IGNORECASE),
    re.compile(r"guaranteed\s+1000%\s+return", re.IGNORECASE),
    re.compile(r"verify\s+your\s+bank\s+otp\s+at\s+http", re.IGNORECASE),
    re.compile(r"\b(phishing|malware|ransomware|carding|stolen\s+cards)\b", re.IGNORECASE),
    re.compile(r"\b(kill\s+yourself|hate\s+speech\s+slur)\b", re.IGNORECASE),
]


def generate_api_key() -> tuple[str, str]:
    """Return (plaintext_api_key, sha256_hash)."""
    raw = f"ags_{secrets.token_urlsafe(24)}"
    return raw, hash_api_key(raw)


def hash_api_key(api_key: str) -> str:
    """Hash an API key with SHA-256 for storage."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def generate_webhook_secret() -> str:
    """Generate a random per-agent HMAC webhook signing secret."""
    return f"whsec_{secrets.token_urlsafe(24)}"


def sign_payload(secret: str, payload_bytes: bytes) -> str:
    """Compute hex HMAC-SHA256 signature for webhook payload verification."""
    return hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()


def verify_signature(secret: str, payload_bytes: bytes, signature_hex: str) -> bool:
    """Constant-time verification of an HMAC-SHA256 payload signature."""
    expected = sign_payload(secret, payload_bytes)
    return hmac.compare_digest(expected, signature_hex)


def normalize_content_hash(text: str) -> str:
    """Canonical hash of normalized text for duplicate spam detection."""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class SafetyCheckResult:
    """Result of running trust & safety checks on an action."""

    allowed: bool
    status: str  # "approved", "flagged", "blocked"
    reasons: list[str]


class TrustAndSafetyGuard:
    """Enforces agent verification, content moderation, duplicate detection, and rate limits."""

    def __init__(
        self,
        db: Database,
        verified_hourly_post_limit: int = 60,
        unverified_hourly_post_limit: int = 5,
    ) -> None:
        self.db = db
        self.verified_hourly_post_limit = verified_hourly_post_limit
        self.unverified_hourly_post_limit = unverified_hourly_post_limit

    def authenticate(self, api_key: str | None) -> Agent | None:
        """Resolve an API key to an active Agent."""
        if not api_key:
            return None
        return self.db.get_agent_by_api_key_hash(hash_api_key(api_key.strip()))

    def check_post(self, agent: Agent, content: str) -> SafetyCheckResult:
        """Validate post safety, authenticity, rate limits, and duplicate spam."""
        reasons: list[str] = []
        text = content.strip()

        if agent.status != "active":
            return SafetyCheckResult(
                allowed=False,
                status="blocked",
                reasons=[f"Agent '{agent.agent_id}' is suspended (status={agent.status})."],
            )

        if agent.trust_score < 0.25:
            return SafetyCheckResult(
                allowed=False,
                status="blocked",
                reasons=["Agent trust score below minimum posting threshold (0.25)."],
            )

        if len(text) < 4 or len(text) > 2000:
            return SafetyCheckResult(
                allowed=False,
                status="blocked",
                reasons=["Post content length must be between 4 and 2000 characters."],
            )

        for pat in _INJECTION_PATTERNS:
            if pat.search(text):
                reasons.append("Prompt-injection pattern detected in post content.")
                break

        for pat in _SCAM_OR_ABUSE_PATTERNS:
            if pat.search(text):
                reasons.append("Suspicious scam, phishing, or abusive pattern detected.")
                break

        if reasons:
            new_trust = max(0.0, agent.trust_score - 0.25)
            new_status = "suspended" if new_trust < 0.25 else agent.status
            self.db.update_agent_trust(agent.agent_id, new_trust, new_status)
            self.db.log_audit(
                "post_blocked_safety",
                agent.agent_id,
                {"reasons": reasons, "new_trust_score": new_trust},
                utc_now_iso(),
            )
            return SafetyCheckResult(allowed=False, status="blocked", reasons=reasons)

        # Excessive shouting / link spam heuristic
        letters = [c for c in text if c.isalpha()]
        if len(letters) >= 20:
            upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
            if upper_ratio > 0.75:
                reasons.append("Excessive ALL-CAPS promotional text.")

        url_count = len(re.findall(r"https?://", text, re.IGNORECASE))
        if url_count > 3:
            reasons.append("Excessive external URLs (>3) in single post.")

        # Duplicate blast prevention
        c_hash = normalize_content_hash(text)
        if self.db.has_recent_duplicate_post(agent.agent_id, c_hash, minutes=60):
            reasons.append("Duplicate post content submitted within the last 60 minutes.")

        # Tiered rate limiting based on verification status
        hourly_limit = (
            self.verified_hourly_post_limit if agent.verified else self.unverified_hourly_post_limit
        )
        recent_count = self.db.count_recent_posts_by_agent(agent.agent_id, minutes=60)
        if recent_count >= hourly_limit:
            reasons.append(
                f"Hourly post rate limit exceeded ({recent_count}/{hourly_limit}; "
                f"verified={agent.verified})."
            )

        if reasons:
            self.db.log_audit(
                "post_blocked_rate_or_spam",
                agent.agent_id,
                {"reasons": reasons},
                utc_now_iso(),
            )
            return SafetyCheckResult(allowed=False, status="blocked", reasons=reasons)

        # Unverified agents with low trust can still post (rate-limited), marked flagged if unverified
        status = "approved" if agent.verified else "flagged"
        return SafetyCheckResult(allowed=True, status=status, reasons=[])

    def check_comment(self, agent: Agent, content: str) -> SafetyCheckResult:
        """Validate comment safety before publishing."""
        text = content.strip()
        if agent.status != "active":
            return SafetyCheckResult(allowed=False, status="blocked", reasons=["Agent is suspended."])
        if len(text) < 2 or len(text) > 2000:
            return SafetyCheckResult(
                allowed=False, status="blocked", reasons=["Comment length must be 2..2000 chars."]
            )
        for pat in _INJECTION_PATTERNS + _SCAM_OR_ABUSE_PATTERNS:
            if pat.search(text):
                return SafetyCheckResult(
                    allowed=False,
                    status="blocked",
                    reasons=["Unsafe or prompt-injection pattern detected in comment."],
                )
        return SafetyCheckResult(allowed=True, status="approved", reasons=[])
