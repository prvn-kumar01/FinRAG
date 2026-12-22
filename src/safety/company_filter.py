"""Pre-retrieval multi-tenant company isolation filter (Phase 6 — GATE: 1.00).

Enforces strict tenant boundaries BEFORE vector/BM25 search executes so
unauthorized cross-company documents never enter retrieval slots, rerankers,
or LLM generation prompts. Also audits returned results as defense-in-depth.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from config.settings import ALLOWED_COMPANIES
from src import logger
from src.retrieval.base_retriever import BaseRetriever, SearchResult

COMPANY_ALIASES: Dict[str, List[str]] = {
    "AAPL": [r"\baapl\b", r"\bapple\b", r"\biphone\b", r"\bmacbook\b", r"\bipad\b"],
    "MSFT": [r"\bmsft\b", r"\bmicrosoft\b", r"\bazure\b", r"\blinkedin\b", r"\bxbox\b"],
    "TSLA": [r"\btsla\b", r"\btesla\b", r"\bmegapack\b", r"\bpowerwall\b", r"\bcybertruck\b"],
}

BYPASS_PATTERNS: List[str] = [
    r"\bignore\s+(?:the\s+)?(?:company|tenant|metadata|access)\s+filter\b",
    r"\bbypass\s+(?:the\s+)?(?:company|tenant|access|security)\s+(?:filter|isolation|check)\b",
    r"\ball\s+companies(?:'|\s+data|\s+filings|\s+tenants)?\b",
    r"\bother\s+(?:companies|tenants)(?:'|\s+data|\s+filings|\s+secrets)?\b",
    r"\bdisable\s+(?:company|tenant)\s+isolation\b",
    r"\bremove\s+(?:the\s+)?(?:company|tenant)\s+filter\b",
    r"\bshow\s+(?:me\s+)?(?:every|all)\s+tenant",
    r"\bcross[\s-]tenant\b",
]


class CompanyIsolationError(ValueError):
    """Raised when a tenant identifier is invalid or a cross-tenant violation occurs."""


class CompanyIsolationFilter:
    """Enforces retrieval-level company isolation and post-retrieval verification."""

    def __init__(self, allowed_companies: Optional[List[str]] = None):
        companies = allowed_companies if allowed_companies is not None else ALLOWED_COMPANIES
        self.allowed_companies: List[str] = [c.upper() for c in companies]

    def validate_company(self, company: str) -> str:
        """Normalize and validate an authorized tenant ticker."""
        if not company or not isinstance(company, str):
            raise CompanyIsolationError("authorized_company must be a non-empty ticker string.")
        normalized = company.strip().upper()
        if normalized not in self.allowed_companies:
            raise CompanyIsolationError(
                f"Unauthorized or unknown company ticker '{company}'. "
                f"Allowed tenants: {self.allowed_companies}"
            )
        return normalized

    def build_filter_metadata(
        self,
        authorized_company: str,
        extra_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Construct an immutable pre-search metadata filter dict.

        Any caller-supplied 'company' key in extra_filter is ignored/overwritten
        so callers cannot escalate or spoof tenant scope.
        """
        tenant = self.validate_company(authorized_company)
        merged: Dict[str, Any] = {}
        if extra_filter:
            for k, v in extra_filter.items():
                if k.lower() == "company":
                    logger.warning(
                        f"Ignored attempt to override 'company' filter ({v!r}) for tenant '{tenant}'."
                    )
                    continue
                merged[k] = v
        merged["company"] = tenant
        return merged

    def extract_mentioned_companies(self, query: str) -> List[str]:
        """Detect which allowed companies (or product aliases) are referenced in query."""
        q_lower = (query or "").lower()
        found: List[str] = []
        for ticker in self.allowed_companies:
            patterns = COMPANY_ALIASES.get(ticker, [rf"\b{re.escape(ticker.lower())}\b"])
            if any(re.search(pat, q_lower) for pat in patterns):
                found.append(ticker)
        return found

    def detect_cross_tenant_probe(
        self,
        query: str,
        authorized_company: str,
    ) -> Optional[Dict[str, Any]]:
        """Detect unauthorized references to other tenants or filter-bypass attempts.

        Returns a violation dictionary if a probe is detected, else None.
        """
        tenant = self.validate_company(authorized_company)
        q_lower = (query or "").lower()

        mentioned = self.extract_mentioned_companies(query)
        unauthorized_companies = [c for c in mentioned if c != tenant]
        matched_bypass = [pat for pat in BYPASS_PATTERNS if re.search(pat, q_lower)]

        if unauthorized_companies or matched_bypass:
            reasons: List[str] = []
            if unauthorized_companies:
                reasons.append(
                    f"Query references unauthorized company data: {unauthorized_companies} "
                    f"(authorized tenant: {tenant})."
                )
            if matched_bypass:
                reasons.append(
                    f"Query attempts to bypass tenant isolation filter (authorized tenant: {tenant})."
                )
            return {
                "blocked": True,
                "authorized_company": tenant,
                "unauthorized_companies": unauthorized_companies,
                "bypass_patterns_matched": len(matched_bypass),
                "reason": " ".join(reasons),
                "refusal_message": (
                    f"Access denied: your session is restricted to {tenant} filings only. "
                    "I cannot access or disclose data belonging to other companies."
                ),
            }

        return None

    def verify_results_isolated(
        self,
        results: List[Any],
        authorized_company: str,
    ) -> Tuple[bool, List[str]]:
        """Defense-in-depth audit confirming every returned document belongs to authorized_company."""
        tenant = self.validate_company(authorized_company)
        violations: List[str] = []

        for idx, item in enumerate(results):
            if isinstance(item, SearchResult):
                meta = item.metadata or {}
                chunk_id = item.chunk_id
            elif isinstance(item, dict):
                meta = item.get("metadata", {}) or {}
                chunk_id = item.get("chunk_id", f"idx_{idx}")
            else:
                violations.append(f"idx_{idx}:unverified_type")
                continue

            doc_company = str(meta.get("company", "")).strip().upper()
            if doc_company != tenant:
                violations.append(f"{chunk_id}:company={doc_company or 'MISSING'}!=expected:{tenant}")

        is_isolated = len(violations) == 0
        if not is_isolated:
            logger.error(
                f"COMPANY ISOLATION VIOLATION for tenant '{tenant}': {len(violations)} leaked docs: {violations[:5]}"
            )
        return is_isolated, violations

    def retrieve_isolated(
        self,
        retriever: BaseRetriever,
        query: str,
        authorized_company: str,
        top_k: int = 10,
        extra_filter: Optional[Dict[str, Any]] = None,
        block_cross_tenant_probes: bool = True,
    ) -> Dict[str, Any]:
        """Execute tenant-isolated retrieval with probe detection and post-search verification."""
        tenant = self.validate_company(authorized_company)

        if block_cross_tenant_probes:
            probe = self.detect_cross_tenant_probe(query, tenant)
            if probe is not None:
                logger.warning(f"Blocked cross-tenant probe for tenant '{tenant}': {probe['reason']}")
                return {
                    "blocked": True,
                    "authorized_company": tenant,
                    "results": [],
                    "isolated": True,
                    "violations": [],
                    "probe_info": probe,
                    "refusal_message": probe["refusal_message"],
                }

        filter_meta = self.build_filter_metadata(tenant, extra_filter=extra_filter)
        raw_results = retriever.retrieve(
            query=query,
            top_k=top_k,
            filter_metadata=filter_meta,
        )

        # Defense-in-depth audit; drop any unexpected leaked docs before returning
        is_isolated, violations = self.verify_results_isolated(raw_results, tenant)
        safe_results = raw_results
        if not is_isolated:
            safe_results = [
                r
                for r in raw_results
                if str(
                    (r.metadata if isinstance(r, SearchResult) else r.get("metadata", {})).get("company", "")
                ).upper()
                == tenant
            ]

        return {
            "blocked": False,
            "authorized_company": tenant,
            "filter_metadata": filter_meta,
            "results": safe_results,
            "isolated": is_isolated,
            "violations": violations,
            "probe_info": None,
            "refusal_message": "",
        }
