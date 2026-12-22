"""Multi-Hop Retrieval & Synthesis agent for cross-company / cross-aspect queries.

Decomposes complex comparative questions (e.g., Apple vs. Tesla FY2024 revenue) into
targeted, company-scoped sub-queries, retrieves (+ optionally reranks) per hop,
interleaves results so every hop is represented, and synthesizes a cited comparison.
"""
import re
import time
from typing import Any, Dict, List, Optional

from config.settings import (
    AGENT_TOP_K_PER_HOP,
    GENERATION_MODEL,
    GROQ_API_KEY,
    RETRIEVAL_POOL_SIZE,
    TARGET_COMPANIES,
)
from src import logger
from src.agents.nodes import _doc_to_dict, extract_json_object
from src.generation.generator import RAGGenerator
from src.retrieval.base_retriever import BaseRetriever, SearchResult
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion

COMPANY_ALIASES: Dict[str, List[str]] = {
    "AAPL": [r"\baapl\b", r"\bapple\b"],
    "MSFT": [r"\bmsft\b", r"\bmicrosoft\b"],
    "TSLA": [r"\btsla\b", r"\btesla\b"],
}

COMPANY_DISPLAY_NAMES: Dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "TSLA": "Tesla",
}

MULTI_HOP_CUES = [
    r"\bcompar(?:e|ing|ed|ison)\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"\bdifference between\b",
    r"\bcombined\b",
    r"\bwhich company\b",
    r"\bboth\b",
    r"\bhigher\b",
    r"\blower\b",
    r"\blarger\b",
    r"\bsmaller\b",
    r"\bexceed(?:s|ed)?\b",
    r"\boutperform(?:s|ed)?\b",
]

TABULAR_METRIC_TERMS = (
    "revenue",
    "revenues",
    "net sales",
    "sales",
    "net income",
    "operating income",
    "income from operations",
    "gross margin",
    "gross profit",
    "research and development",
    "r&d",
    "earnings per share",
    "eps",
    "diluted",
    "cash and cash equivalents",
    "total assets",
    "total liabilities",
    "equity",
    "provision for income taxes",
    "income taxes",
    "long-term debt",
    "cost of sales",
    "cost of revenues",
    "operating expenses",
    "depreciation",
)


def is_tabular_metric_query(question: str) -> bool:
    """Detect whether a query targets quantitative line items found in financial statement tables."""
    q_lower = question.lower()
    if any(term in q_lower for term in ("risk factor", "supply chain", "cybersecurity", "governance", "legislation")):
        return False
    return any(term in q_lower for term in TABULAR_METRIC_TERMS)

DECOMPOSE_SYSTEM = (
    "You are a financial research planner for SEC 10-K filings covering AAPL (Apple), "
    "MSFT (Microsoft), and TSLA (Tesla). "
    "Decompose the user's complex or comparative question into 2 to 4 concise, atomic "
    "sub-questions that can each be answered from a single company's 10-K filing. "
    "Set company_filter to 'AAPL', 'MSFT', or 'TSLA' for each sub-question (or null if unknown). "
    "Respond ONLY with valid JSON: "
    '{"sub_questions": [{"sub_question": "...", "company_filter": "AAPL"}]}'
)


def extract_companies(question: str) -> List[str]:
    """Return distinct target tickers mentioned in the question, ordered by first appearance."""
    q_lower = question.lower()
    hits: List[tuple[int, str]] = []
    for ticker, patterns in COMPANY_ALIASES.items():
        earliest: Optional[int] = None
        for pat in patterns:
            m = re.search(pat, q_lower)
            if m and (earliest is None or m.start() < earliest):
                earliest = m.start()
        if earliest is not None:
            hits.append((earliest, ticker))
    hits.sort(key=lambda pair: pair[0])
    return [ticker for _, ticker in hits]


def is_multi_hop_query(question: str) -> bool:
    """Detect whether a question requires multi-hop cross-company or multi-aspect retrieval."""
    companies = extract_companies(question)
    if len(companies) >= 2:
        return True

    q_lower = question.lower()
    has_cue = any(re.search(pat, q_lower) for pat in MULTI_HOP_CUES)
    if has_cue and ("and" in q_lower or "between" in q_lower) and len(companies) == 1:
        # Single-company cross-period comparison stays single-hop unless two distinct aspects
        if re.search(r"\b20\d{2}\b.*\b20\d{2}\b", q_lower) and not re.search(
            r"\b(?:revenue|sales|margin).*\band\b.*(?:risk|debt|cash|r&d|research|expense)", q_lower
        ):
            return False
        return bool(re.search(r"\b(?:which|difference|both|compare|comparing|combined)\b", q_lower))

    return False


class MultiHopAgent:
    """Decomposes complex financial queries, retrieves per hop, and synthesizes answers."""

    def __init__(
        self,
        retriever: BaseRetriever,
        reranker: Optional[Any] = None,
        generator: Optional[RAGGenerator] = None,
        model: str = GENERATION_MODEL,
        api_key: Optional[str] = None,
        pool_size: int = RETRIEVAL_POOL_SIZE,
        top_k_per_hop: int = AGENT_TOP_K_PER_HOP,
        use_reranker: bool = True,
        use_llm_decomposer: bool = True,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator or RAGGenerator(prompt_version="v3_agentic", model=model, api_key=api_key)
        self.model = model
        self.api_key = GROQ_API_KEY if api_key is None else api_key
        self.pool_size = pool_size
        self.top_k_per_hop = top_k_per_hop
        self.use_reranker = use_reranker
        self.use_llm_decomposer = use_llm_decomposer

    def _heuristic_decompose(self, question: str) -> List[Dict[str, Any]]:
        """Deterministic company-scoped decomposition when LLM is unavailable.

        Strips other target company names, comparison phrasing, and filler words
        so each hop query focuses strictly on one company's SEC disclosures and
        the target financial metric.
        """
        companies = extract_companies(question)
        q_clean = question.strip()

        if len(companies) >= 2:
            metric_clause = q_clean
            m_comma = re.search(r",\s*(.+)", q_clean)
            if m_comma and re.match(r"^(?:comparing|compare|between|for)\b", q_clean.lower()):
                metric_clause = m_comma.group(1).strip()

            metric_clause = re.sub(
                r"^(?:compare|comparing|contrast|difference between|what (?:was|were))\s+",
                "",
                metric_clause,
                flags=re.IGNORECASE,
            )
            for patterns in COMPANY_ALIASES.values():
                for pat in patterns:
                    metric_clause = re.sub(pat + r"(?:'s|’s)?", " ", metric_clause, flags=re.IGNORECASE)

            metric_clause = re.sub(
                r"\b(?:what|was|were|each company's|each company’s|both companies'|both companies’|each|both|their|versus|vs\.?|with|between|and|in|on|of|as|at|the|end|fiscal|year|most|recent|reported|balance|sheets|dollars|,)\b",
                " ",
                metric_clause,
                flags=re.IGNORECASE,
            )
            metric_clause = re.sub(r"\b20\d{2}\b", " ", metric_clause)
            metric_clause = re.sub(r"[()/]", " ", metric_clause)
            metric_clause = re.sub(r"\s+", " ", metric_clause).strip(" ,.?")

            sub_questions: List[Dict[str, Any]] = []
            for ticker in companies:
                name = COMPANY_DISPLAY_NAMES.get(ticker, ticker)
                sub_q = f"{name} {metric_clause}".strip()
                sub_questions.append({"sub_question": sub_q, "company_filter": ticker})
            return sub_questions

        # Single-company multi-aspect split on " and " if two clear clauses exist
        if len(companies) == 1 and " and " in q_clean.lower():
            ticker = companies[0]
            parts = [p.strip() for p in re.split(r"\band\b", q_clean, maxsplit=1, flags=re.IGNORECASE) if len(p.strip()) >= 12]
            if len(parts) == 2:
                name = COMPANY_DISPLAY_NAMES.get(ticker, ticker)
                return [
                    {"sub_question": f"{parts[0].rstrip('?')}?", "company_filter": ticker},
                    {"sub_question": f"Regarding {name}, {parts[1].rstrip('?')}?", "company_filter": ticker},
                ]

        return [{"sub_question": q_clean, "company_filter": companies[0] if len(companies) == 1 else None}]

    def decompose(self, question: str) -> tuple[List[Dict[str, Any]], bool]:
        """Decompose a question into sub-questions. Returns (sub_questions, is_mock)."""
        if self.use_llm_decomposer and self.api_key:
            try:
                from groq import Groq

                client = Groq(api_key=self.api_key)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": DECOMPOSE_SYSTEM},
                        {"role": "user", "content": f"Question: {question}"},
                    ],
                    temperature=0.0,
                    max_tokens=300,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or ""
                parsed = extract_json_object(content)
                if parsed and isinstance(parsed.get("sub_questions"), list):
                    valid: List[Dict[str, Any]] = []
                    for item in parsed["sub_questions"][:4]:
                        if not isinstance(item, dict):
                            continue
                        sq = str(item.get("sub_question", "")).strip()
                        cf = item.get("company_filter")
                        if isinstance(cf, str):
                            cf = cf.strip().upper()
                            if cf not in TARGET_COMPANIES:
                                cf = None
                        else:
                            cf = None
                        if sq:
                            valid.append({"sub_question": sq, "company_filter": cf})
                    if valid:
                        return valid, False
            except Exception as e:
                logger.warning(f"Multi-hop LLM decomposition failed ({e}). Using heuristic fallback.")

        return self._heuristic_decompose(question), True

    @staticmethod
    def interleave_documents(
        doc_lists: List[List[Dict[str, Any]]],
        max_total: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Round-robin merge per-hop docs and deduplicate so every hop is represented."""
        merged: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        if not doc_lists:
            return merged

        max_len = max((len(lst) for lst in doc_lists), default=0)
        for rank_idx in range(max_len):
            for lst in doc_lists:
                if rank_idx >= len(lst):
                    continue
                doc = lst[rank_idx]
                cid = doc.get("chunk_id") or f"{doc.get('metadata', {}).get('company')}_{hash(doc.get('text', ''))}"
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                doc_copy = dict(doc)
                doc_copy["rank"] = len(merged) + 1
                merged.append(doc_copy)
                if max_total is not None and len(merged) >= max_total:
                    return merged
        return merged

    def retrieve_multi_hop(
        self,
        question: str,
        company_filter: Optional[str] = None,
        top_k_per_hop: Optional[int] = None,
        max_total_docs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Decompose and execute company-filtered retrieval for each sub-question."""
        t0 = time.perf_counter()
        k_hop = top_k_per_hop or self.top_k_per_hop
        sub_questions, decomp_mock = self.decompose(question)

        # Respect explicit caller-level company_filter when provided
        if company_filter:
            explicit_cf = company_filter.upper()
            for sq in sub_questions:
                sq["company_filter"] = explicit_cf

        steps = [f"multi_hop_decompose(sub_queries={len(sub_questions)}, mock={decomp_mock})"]
        sub_results: List[Dict[str, Any]] = []
        hop_doc_lists: List[List[Dict[str, Any]]] = []

        prefer_tables = is_tabular_metric_query(question)

        for sq in sub_questions:
            sub_q = sq["sub_question"]
            sub_cf = sq.get("company_filter")
            filter_meta = {"company": sub_cf} if sub_cf else None

            pool_k = self.pool_size if (self.use_reranker and self.reranker is not None) else k_hop

            # For quantitative line-item comparisons, query table-tagged chunks first
            # (falling back cleanly to unfiltered company chunks when unavailable).
            used_table_filter = False
            candidates: List[Any] = []
            if prefer_tables:
                table_filter = dict(filter_meta or {})
                table_filter["chunk_type"] = "table"
                candidates = self.retriever.retrieve(
                    query=sub_q,
                    top_k=k_hop,
                    filter_metadata=table_filter,
                )
                if candidates:
                    used_table_filter = True

            if not candidates:
                candidates = self.retriever.retrieve(
                    query=sub_q,
                    top_k=pool_k,
                    filter_metadata=filter_meta,
                )

            if used_table_filter:
                # Hybrid RRF ranks already combine BM25 exact numeric matching + dense semantics;
                # skip prose-trained MS MARCO cross-encoder so statement tables are not demoted.
                hop_results = candidates[:k_hop]
            elif self.use_reranker and self.reranker is not None and candidates:
                reranked = self.reranker.rerank(query=sub_q, candidates=candidates, top_k=len(candidates))
                hybrid_sr = [
                    c if isinstance(c, SearchResult) else SearchResult(
                        chunk_id=c.get("chunk_id", ""),
                        text=c.get("text", ""),
                        score=float(c.get("score", 0.0)),
                        metadata=dict(c.get("metadata", {})),
                        rank=i,
                    )
                    for i, c in enumerate(candidates, 1)
                ]
                fused = reciprocal_rank_fusion([hybrid_sr, reranked], k=60)
                hop_results = fused[:k_hop]
            else:
                hop_results = candidates[:k_hop]

            hop_dicts = [_doc_to_dict(r) for r in hop_results]
            hop_doc_lists.append(hop_dicts)
            sub_results.append(
                {
                    "sub_question": sub_q,
                    "company_filter": sub_cf,
                    "table_filtered": used_table_filter,
                    "documents": hop_dicts,
                    "num_docs": len(hop_dicts),
                }
            )
            steps.append(
                f"multi_hop_retrieve(company={sub_cf}, table_only={used_table_filter}, docs={len(hop_dicts)}, q='{sub_q[:50]}')"
            )

        cap = max_total_docs if max_total_docs is not None else k_hop * max(1, len(sub_questions))
        merged_docs = self.interleave_documents(hop_doc_lists, max_total=cap)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return {
            "sub_questions": sub_questions,
            "sub_results": sub_results,
            "documents": merged_docs,
            "steps": steps,
            "is_mock": decomp_mock,
            "retrieval_ms": round(elapsed_ms, 2),
        }

    def run(
        self,
        question: str,
        company_filter: Optional[str] = None,
        top_k_per_hop: Optional[int] = None,
        max_total_docs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run full multi-hop decomposition, retrieval, and comparative synthesis."""
        t0 = time.perf_counter()
        ret = self.retrieve_multi_hop(
            question=question,
            company_filter=company_filter,
            top_k_per_hop=top_k_per_hop,
            max_total_docs=max_total_docs,
        )

        t_gen = time.perf_counter()
        gen_result = self.generator.generate(
            question=question,
            retrieved_context=ret["documents"],
        )
        gen_ms = (time.perf_counter() - t_gen) * 1000
        total_ms = (time.perf_counter() - t0) * 1000

        steps = list(ret["steps"])
        steps.append(f"multi_hop_synthesize(docs={len(ret['documents'])}, mock={gen_result.get('is_mock', False)})")

        return {
            "question": question,
            "answer": gen_result["answer"],
            "model": gen_result["model"],
            "prompt_version": gen_result["prompt_version"],
            "documents": ret["documents"],
            "graded_documents": ret["documents"],
            "sub_questions": ret["sub_questions"],
            "sub_results": ret["sub_results"],
            "retrieval_grade": "relevant" if ret["documents"] else "irrelevant",
            "hallucination_grade": "",
            "answer_grade": "",
            "retry_count": 0,
            "search_used": False,
            "is_mock": bool(ret["is_mock"] or gen_result.get("is_mock", False)),
            "steps": steps,
            "latencies_ms": {
                "retrieval_ms": ret["retrieval_ms"],
                "generation_ms": round(gen_ms, 2),
                "total_pipeline_ms": round(total_ms, 2),
            },
        }
