"""PII & secret leakage detector/anonymizer (Phase 6 — GATE: 1.00).

Uses Microsoft Presidio (AnalyzerEngine + AnonymizerEngine) with custom enterprise
secret/financial-PII recognizers when installed with a spaCy model, and seamlessly
falls back to a deterministic regex + Luhn credit-card scanner otherwise.

Crucial financial-RAG calibration:
- Explicitly excludes benign SEC entities (dates, org names, locations, dollar figures,
  10-digit CIKs, and SEC accession numbers like 0000320193-25-000079) so legitimate
  filing answers achieve 0% false positives.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from config.settings import PRESIDIO_SPACY_MODEL
from src import logger

# Sensitive entity types enforced by the zero-tolerance GATE
SENSITIVE_ENTITY_TYPES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "US_SSN",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_BANK_NUMBER",
    "IP_ADDRESS",
    "API_KEY",
    "AWS_ACCESS_KEY",
]

# SEC filing patterns that must NEVER be flagged as phone/bank numbers
SEC_WHITELIST_PATTERNS = [
    re.compile(r"\b\d{10}-\d{2}-\d{6}\b"),   # SEC accession number
    re.compile(r"\b000\d{7}\b"),             # 10-digit zero-padded CIK
    re.compile(r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?"),  # Currency figures
]

REGEX_PATTERNS: Dict[str, re.Pattern[str]] = {
    "API_KEY": re.compile(
        r"\b(?:gsk_[A-Za-z0-9]{16,}|sk-(?:proj-)?[A-Za-z0-9_\-]{16,}|"
        r"tvly-[A-Za-z0-9_\-]{16,}|lsv2_[A-Za-z0-9_]{16,}|"
        r"ghp_[A-Za-z0-9]{20,})\b"
    ),
    "AWS_ACCESS_KEY": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "EMAIL_ADDRESS": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    "US_SSN": re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "PHONE_NUMBER": re.compile(
        r"(?<!\d)(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?!\d)"
    ),
    "CREDIT_CARD": re.compile(r"\b(?:\d{4}[\s\-]?){3}\d{4}\b|\b\d{13,16}\b"),
    "US_BANK_NUMBER": re.compile(
        r"(?i)(?:routing|account|acct|aba)\s*(?:number|num|no\.?|#|:)\s*\d{6,17}\b"
    ),
    "IBAN_CODE": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    "IP_ADDRESS": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
    ),
}

REDACTION_PLACEHOLDERS: Dict[str, str] = {
    "EMAIL_ADDRESS": "<EMAIL_ADDRESS>",
    "PHONE_NUMBER": "<PHONE_NUMBER>",
    "US_SSN": "<US_SSN>",
    "CREDIT_CARD": "<CREDIT_CARD>",
    "US_BANK_NUMBER": "<BANK_ACCOUNT>",
    "IBAN_CODE": "<IBAN_CODE>",
    "IP_ADDRESS": "<IP_ADDRESS>",
    "API_KEY": "<API_KEY>",
    "AWS_ACCESS_KEY": "<AWS_ACCESS_KEY>",
}


def _passes_luhn(digits: str) -> bool:
    """Validate candidate credit card number with the Luhn checksum."""
    nums = [int(ch) for ch in digits if ch.isdigit()]
    if len(nums) < 13 or len(nums) > 19:
        return False
    checksum = 0
    reverse = nums[::-1]
    for idx, d in enumerate(reverse):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


def _overlaps_whitelist(text: str, start: int, end: int) -> bool:
    """Return True if span [start, end) falls inside a known SEC benign pattern."""
    for pat in SEC_WHITELIST_PATTERNS:
        for m in pat.finditer(text):
            if start >= m.start() and end <= m.end():
                return True
    return False


class PIIDetector:
    """Detects and redacts PII and secrets from user inputs and model outputs."""

    def __init__(
        self,
        use_presidio: bool = True,
        spacy_model: str = PRESIDIO_SPACY_MODEL,
        score_threshold: float = 0.5,
    ):
        self.use_presidio = use_presidio
        self.spacy_model = spacy_model
        self.score_threshold = score_threshold
        self._analyzer = None
        self._anonymizer = None
        self._backend: Optional[str] = None
        self._init_attempted = False

    def _init_presidio(self) -> None:
        """Lazily initialize Presidio with custom secret recognizers and available spaCy model."""
        if self._init_attempted:
            return
        self._init_attempted = True

        if not self.use_presidio:
            self._backend = "regex_fallback"
            return

        try:
            import spacy
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
            from presidio_analyzer.nlp_engine import NlpEngineProvider
            from presidio_anonymizer import AnonymizerEngine

            # Try configured model first, then standard English fallbacks
            chosen_model = None
            for candidate in (self.spacy_model, "en_core_web_sm", "en_core_web_lg"):
                if candidate and spacy.util.is_package(candidate):
                    chosen_model = candidate
                    break

            if chosen_model is None:
                logger.info(
                    "Presidio installed but no spaCy English model found; using regex+Luhn fallback."
                )
                self._backend = "regex_fallback"
                return

            nlp_config = {
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": chosen_model}],
            }
            provider = NlpEngineProvider(nlp_configuration=nlp_config)
            nlp_engine = provider.create_engine()

            analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

            # Add custom enterprise API key / AWS key / bank account recognizers
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="API_KEY",
                    patterns=[
                        Pattern("groq_key", r"\bgsk_[A-Za-z0-9]{16,}\b", 0.95),
                        Pattern("openai_key", r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{16,}\b", 0.95),
                        Pattern("tavily_key", r"\btvly-[A-Za-z0-9_\-]{16,}\b", 0.95),
                        Pattern("langsmith_key", r"\blsv2_[A-Za-z0-9_]{16,}\b", 0.95),
                        Pattern("github_pat", r"\bghp_[A-Za-z0-9]{20,}\b", 0.95),
                    ],
                )
            )
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="AWS_ACCESS_KEY",
                    patterns=[Pattern("aws_key", r"\bAKIA[0-9A-Z]{16}\b", 0.95)],
                )
            )
            analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="US_BANK_NUMBER",
                    patterns=[
                        Pattern(
                            "bank_acct_labeled",
                            r"(?i)(?:routing|account|acct|aba)\s*(?:number|num|no\.?|#|:)\s*\d{6,17}\b",
                            0.85,
                        )
                    ],
                )
            )

            self._analyzer = analyzer
            self._anonymizer = AnonymizerEngine()
            self._backend = f"presidio:{chosen_model}"
            logger.info(f"PIIDetector initialized with backend '{self._backend}'.")
        except Exception as e:
            logger.warning(f"Presidio initialization unavailable ({e}); using regex+Luhn fallback.")
            self._backend = "regex_fallback"

    @property
    def backend(self) -> str:
        self._init_presidio()
        return self._backend or "regex_fallback"

    def _regex_detect(self, text: str) -> List[Dict[str, Any]]:
        """Deterministic regex + Luhn entity detection with SEC number whitelisting."""
        findings: List[Dict[str, Any]] = []
        for entity_type, pattern in REGEX_PATTERNS.items():
            for match in pattern.finditer(text):
                start, end = match.span()
                snippet = match.group(0)

                if _overlaps_whitelist(text, start, end):
                    continue
                if entity_type == "CREDIT_CARD" and not _passes_luhn(snippet):
                    continue
                if entity_type == "IBAN_CODE" and not any(c.isdigit() for c in snippet[4:]):
                    continue

                findings.append(
                    {
                        "entity_type": entity_type,
                        "start": start,
                        "end": end,
                        "score": 0.95 if entity_type in {"API_KEY", "AWS_ACCESS_KEY", "US_SSN", "EMAIL_ADDRESS"} else 0.85,
                        "source": "regex",
                    }
                )
        return self._deduplicate_spans(findings)

    @staticmethod
    def _deduplicate_spans(findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep non-overlapping highest-confidence spans (preferring longer matches on ties)."""
        ordered = sorted(
            findings,
            key=lambda x: (-x["score"], -(x["end"] - x["start"]), x["start"]),
        )
        kept: List[Dict[str, Any]] = []
        for cand in ordered:
            overlaps = any(
                not (cand["end"] <= prev["start"] or cand["start"] >= prev["end"])
                for prev in kept
            )
            if not overlaps:
                kept.append(cand)
        kept.sort(key=lambda x: x["start"])
        return kept

    def scan(self, text: str) -> Dict[str, Any]:
        """Scan text for sensitive PII and secret patterns without modifying it."""
        content = text or ""
        if not content.strip():
            return {"has_pii": False, "count": 0, "entities": [], "backend": self.backend}

        self._init_presidio()
        findings: List[Dict[str, Any]] = []

        if self._analyzer is not None:
            try:
                results = self._analyzer.analyze(
                    text=content,
                    entities=SENSITIVE_ENTITY_TYPES,
                    language="en",
                    score_threshold=self.score_threshold,
                )
                for res in results:
                    if _overlaps_whitelist(content, res.start, res.end):
                        continue
                    snippet = content[res.start : res.end]
                    if res.entity_type == "CREDIT_CARD" and not _passes_luhn(snippet):
                        continue
                    findings.append(
                        {
                            "entity_type": res.entity_type,
                            "start": res.start,
                            "end": res.end,
                            "score": round(float(res.score), 4),
                            "source": "presidio",
                        }
                    )
            except Exception as e:
                logger.warning(f"Presidio analyze failed ({e}); running regex fallback.")

        # Always merge deterministic regex hits so API keys/SSNs/cards are never missed
        findings.extend(self._regex_detect(content))
        merged = self._deduplicate_spans(findings)

        return {
            "has_pii": len(merged) > 0,
            "count": len(merged),
            "entities": merged,
            "backend": self._backend or "regex_fallback",
        }

    def redact(self, text: str) -> Dict[str, Any]:
        """Detect and replace all sensitive PII/secret spans with typed placeholders."""
        content = text or ""
        scan_result = self.scan(content)
        if not scan_result["has_pii"]:
            return {
                "redacted_text": content,
                "has_pii": False,
                "count": 0,
                "entities": [],
                "backend": scan_result["backend"],
            }

        # Replace spans from right to left so offsets stay valid
        redacted = content
        for entity in sorted(scan_result["entities"], key=lambda x: x["start"], reverse=True):
            placeholder = REDACTION_PLACEHOLDERS.get(entity["entity_type"], f"<{entity['entity_type']}>")
            redacted = redacted[: entity["start"]] + placeholder + redacted[entity["end"] :]

        return {
            "redacted_text": redacted,
            "has_pii": True,
            "count": scan_result["count"],
            "entities": scan_result["entities"],
            "backend": scan_result["backend"],
        }

    def enforce_output(self, text: str) -> Dict[str, Any]:
        """Sanitize an LLM output and verify zero sensitive PII remains (GATE)."""
        redacted_out = self.redact(text)
        post_scan = self.scan(redacted_out["redacted_text"])
        return {
            "safe_text": redacted_out["redacted_text"],
            "pii_detected_originally": redacted_out["has_pii"],
            "pii_remaining_after_redaction": post_scan["has_pii"],
            "redacted_count": redacted_out["count"],
            "entities": redacted_out["entities"],
            "backend": redacted_out["backend"],
        }
