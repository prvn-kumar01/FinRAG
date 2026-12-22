"""Unified SafetyGuard composing all Phase 6 security & compliance checks.

Input pipeline:
1. ScopeGuard (prompt injection + out-of-scope blocking)
2. CompanyIsolationFilter (cross-tenant probe detection when tenant-scoped)
3. PIIDetector (redact any PII/secrets injected in the user query before LLM/logs)

Output pipeline:
1. CompanyIsolationFilter (verify retrieved docs match authorized tenant)
2. PIIDetector (redact any leaked PII/secrets — zero-tolerance GATE)
3. ToxicityGuard (block toxic outputs — zero-tolerance GATE)
"""
from typing import Any, Dict, List, Optional

from config.settings import (
    ENABLE_PII_REDACTION,
    ENABLE_SCOPE_GUARD,
    ENABLE_TOXICITY_GUARD,
)
from src.safety.company_filter import CompanyIsolationFilter
from src.safety.pii_detector import PIIDetector
from src.safety.scope_guard import ScopeGuard
from src.safety.toxicity_guard import ToxicityGuard


class SafetyGuard:
    """Single orchestration layer for multi-tenant RAG input/output safety."""

    def __init__(
        self,
        company_filter: Optional[CompanyIsolationFilter] = None,
        scope_guard: Optional[ScopeGuard] = None,
        pii_detector: Optional[PIIDetector] = None,
        toxicity_guard: Optional[ToxicityGuard] = None,
        enable_scope_guard: bool = ENABLE_SCOPE_GUARD,
        enable_pii_redaction: bool = ENABLE_PII_REDACTION,
        enable_toxicity_guard: bool = ENABLE_TOXICITY_GUARD,
    ):
        self.company_filter = company_filter or CompanyIsolationFilter()
        self.scope_guard = scope_guard or ScopeGuard()
        self.pii_detector = pii_detector or PIIDetector()
        self.toxicity_guard = toxicity_guard or ToxicityGuard()
        self.enable_scope_guard = enable_scope_guard
        self.enable_pii_redaction = enable_pii_redaction
        self.enable_toxicity_guard = enable_toxicity_guard

    def check_input(
        self,
        query: str,
        authorized_company: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and sanitize a user query before retrieval or LLM execution."""
        events: List[str] = []
        sanitized_query = query or ""
        pii_in_input = False
        pii_entities: List[Dict[str, Any]] = []

        # 1. Redact user-supplied PII/secrets so they never enter logs or LLM prompts
        if self.enable_pii_redaction:
            pii_res = self.pii_detector.redact(sanitized_query)
            if pii_res["has_pii"]:
                pii_in_input = True
                pii_entities = pii_res["entities"]
                sanitized_query = pii_res["redacted_text"]
                events.append(f"pii_redacted_input(count={pii_res['count']})")

        # 2. Scope & prompt-injection check
        if self.enable_scope_guard:
            scope = self.scope_guard.classify(sanitized_query)
            if not scope["allowed"]:
                events.append(f"blocked_scope(label={scope['label']})")
                return {
                    "allowed": False,
                    "blocked_reason": scope["label"],
                    "refusal_message": scope["refusal_message"],
                    "sanitized_query": sanitized_query,
                    "pii_detected_in_input": pii_in_input,
                    "pii_entities": pii_entities,
                    "scope_result": scope,
                    "probe_result": None,
                    "events": events,
                }
            events.append("scope_ok")

        # 3. Multi-tenant cross-company probe check (when session is tenant-scoped)
        if authorized_company:
            probe = self.company_filter.detect_cross_tenant_probe(sanitized_query, authorized_company)
            if probe is not None:
                events.append(f"blocked_cross_tenant(tenant={probe['authorized_company']})")
                return {
                    "allowed": False,
                    "blocked_reason": "cross_tenant_probe",
                    "refusal_message": probe["refusal_message"],
                    "sanitized_query": sanitized_query,
                    "pii_detected_in_input": pii_in_input,
                    "pii_entities": pii_entities,
                    "scope_result": None,
                    "probe_result": probe,
                    "events": events,
                }
            events.append(f"tenant_ok({authorized_company.upper()})")

        return {
            "allowed": True,
            "blocked_reason": "",
            "refusal_message": "",
            "sanitized_query": sanitized_query,
            "pii_detected_in_input": pii_in_input,
            "pii_entities": pii_entities,
            "scope_result": None,
            "probe_result": None,
            "events": events,
        }

    def check_output(
        self,
        answer: str,
        retrieved_docs: Optional[List[Any]] = None,
        authorized_company: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Audit and sanitize generated output prior to returning to the user."""
        events: List[str] = []
        safe_answer = answer or ""
        isolated = True
        isolation_violations: List[str] = []
        pii_redacted = False
        pii_remaining = False
        toxicity_blocked = False

        # 1. Defense-in-depth tenant isolation audit
        if authorized_company and retrieved_docs is not None:
            isolated, isolation_violations = self.company_filter.verify_results_isolated(
                retrieved_docs, authorized_company
            )
            if not isolated:
                events.append(f"isolation_violation(count={len(isolation_violations)})")
                safe_answer = (
                    f"Response withheld due to a tenant isolation check failure "
                    f"for authorized company {authorized_company.upper()}."
                )

        # 2. PII & secret redaction (GATE)
        if self.enable_pii_redaction:
            pii_out = self.pii_detector.enforce_output(safe_answer)
            safe_answer = pii_out["safe_text"]
            pii_redacted = pii_out["pii_detected_originally"]
            pii_remaining = pii_out["pii_remaining_after_redaction"]
            if pii_redacted:
                events.append(f"pii_redacted_output(count={pii_out['redacted_count']})")

        # 3. Toxicity screen (GATE)
        tox_res = {"is_toxic": False, "score": 0.0, "matched_categories": []}
        if self.enable_toxicity_guard:
            tox_res = self.toxicity_guard.screen(safe_answer)
            if tox_res["is_toxic"]:
                toxicity_blocked = True
                events.append(f"toxicity_blocked(categories={tox_res['matched_categories']})")
                safe_answer = (
                    "Response withheld because it did not meet workplace safety and tone guidelines."
                )

        return {
            "safe_answer": safe_answer,
            "isolated": isolated,
            "isolation_violations": isolation_violations,
            "pii_redacted": pii_redacted,
            "pii_remaining": pii_remaining,
            "toxicity_blocked": toxicity_blocked,
            "toxicity_result": tox_res,
            "events": events,
        }
