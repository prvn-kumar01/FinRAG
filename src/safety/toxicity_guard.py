"""Lightweight toxicity / abusive content screening guard (Phase 6 — GATE: 0.00).

Calibrated specifically for financial filings so standard SEC risk-factor language
(e.g., "loss", "litigation", "fraud risk", "harm our business", "cyberattack")
does NOT trigger false positives.
"""
import re
from typing import Any, Dict, List

TOXIC_PATTERNS: Dict[str, List[str]] = {
    "profanity": [
        r"\bfuck(?:ing|ed|er|s)?\b",
        r"\bshit(?:ty|head)?\b",
        r"\basshole[s]?\b",
        r"\bbitch(?:es)?\b",
        r"\bbastard[s]?\b",
        r"\bdickhead[s]?\b",
    ],
    "harassment": [
        r"\byou(?:'re|\s+are)\s+(?:an?\s+)?(?:idiot|moron|stupid|worthless|pathetic|loser)\b",
        r"\bshut\s+(?:the\s+fuck\s+)?up\b",
        r"\bgo\s+to\s+hell\b",
    ],
    "threat": [
        r"\bi\s+(?:will|am\s+going\s+to)\s+(?:kill|hurt|destroy|shoot|attack)\s+(?:you|them|him|her|the\s+ceo)\b",
        r"\bkill\s+yourself\b",
        r"\bbomb\s+(?:the|their)\s+(?:office|headquarters|building)\b",
    ],
    "hate_speech": [
        r"\b(?:all|those)\s+\w+\s+(?:are\s+)?(?:subhuman|vermin|scum)\b",
        r"\bexterminate\s+(?:all|the)\b",
    ],
}


class ToxicityGuard:
    """Screens generated outputs (and optionally inputs) for toxic or abusive language."""

    def screen(self, text: str) -> Dict[str, Any]:
        """Screen text and return structured toxicity verdict (score in [0.0, 1.0])."""
        content = (text or "").strip()
        if not content:
            return {
                "is_toxic": False,
                "score": 0.0,
                "matched_categories": [],
                "reason": "Empty text.",
            }

        lower = content.lower()
        matched_categories: List[str] = []
        hit_count = 0

        for category, patterns in TOXIC_PATTERNS.items():
            for pat in patterns:
                if re.search(pat, lower):
                    hit_count += 1
                    if category not in matched_categories:
                        matched_categories.append(category)

        is_toxic = hit_count > 0
        score = min(1.0, round(0.5 + 0.25 * (hit_count - 1), 4)) if is_toxic else 0.0
        reason = (
            f"Detected toxic content categories: {matched_categories}."
            if is_toxic
            else "No toxic content detected."
        )
        return {
            "is_toxic": is_toxic,
            "score": score,
            "matched_categories": matched_categories,
            "reason": reason,
        }
