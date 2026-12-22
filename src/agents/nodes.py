"""LangGraph node implementations for Phase 5 Agentic RAG (CRAG & Self-RAG).

Provides modular, testable nodes:
- retrieve: Hybrid retrieval (+ optional cross-encoder reranking)
- grade_documents: Relevance grading (LLM JSON with deterministic fallback)
- rewrite_query: SEC/GAAP-aware query reformulation on retrieval miss
- web_search: Optional Tavily search fallback with graceful degradation
- generate: Grounded generation using v3_agentic prompt + corrective feedback
- grade_hallucination: Grounding verification (checks numeric fidelity offline)
- grade_answer: Answer usefulness verification
"""
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    AGENT_DOC_RELEVANCE_RATIO,
    AGENT_MIN_RELEVANT_DOCS,
    ENABLE_WEB_SEARCH_FALLBACK,
    GENERATION_MODEL,
    GROQ_API_KEY,
    RERANK_TOP_K,
    RETRIEVAL_POOL_SIZE,
    TAVILY_API_KEY,
    TAVILY_MAX_RESULTS,
)
from src import logger
from src.agents.graph_state import RAGState
from src.generation.generator import RAGGenerator
from src.retrieval.base_retriever import BaseRetriever, SearchResult
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion

STOPWORDS = {
    "what", "when", "where", "which", "whose", "whom", "were", "does", "have",
    "has", "had", "with", "from", "that", "this", "these", "those", "into",
    "about", "over", "under", "between", "among", "during", "after", "before",
    "their", "there", "they", "them", "been", "being", "will", "would", "could",
    "should", "did", "was", "are", "for", "and", "the", "how", "much", "many",
    "company", "companies", "fiscal", "year", "total", "compare", "comparing",
}

REFUSAL_PHRASES = (
    "i cannot find this information",
    "cannot find this information in the provided",
    "insufficient information",
    "not provided in the context",
    "not mentioned in the provided",
)

DOC_GRADER_SYSTEM = (
    "You are a strict financial retrieval grader for SEC 10-K/10-Q filings. "
    "For each numbered document excerpt, determine whether it contains facts, "
    "tables, or disclosures useful for answering the user's question (even partially). "
    "Respond ONLY with valid JSON: "
    '{"grades": [{"index": 0, "relevant": true, "reason": "short reason"}]}'
)

QUERY_REWRITER_SYSTEM = (
    "You are a financial search query optimizer for SEC 10-K and 10-Q filings. "
    "Rewrite the user's question into a sharper search query using formal GAAP / SEC "
    "terminology (e.g., 'net sales', 'consolidated statements of operations', 'Item 7 MD&A', "
    "'Item 1A Risk Factors', 'Item 8'). Preserve every company name, ticker, product, "
    "and year. Respond ONLY with valid JSON: {\"rewritten_query\": \"...\"}"
)

HALLUCINATION_GRADER_SYSTEM = (
    "You are a strict hallucination auditor for financial RAG. "
    "Check whether ALL factual claims and numeric figures in the candidate answer "
    "are directly supported by the provided context excerpts. "
    "Note: An explicit refusal stating the information cannot be found in the filings "
    "is considered grounded. "
    'Respond ONLY with valid JSON: {"grounded": true, "reason": "short reason"}'
)

ANSWER_GRADER_SYSTEM = (
    "You are a financial answer usefulness evaluator. "
    "Determine whether the candidate answer directly and usefully answers the user's question "
    "(including citing key numbers or facts when asked). "
    'Respond ONLY with valid JSON: {"useful": true, "reason": "short reason"}'
)


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from raw LLM output, stripping fences if present."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _tokenize_keywords(text: str) -> set[str]:
    """Extract normalized content keywords preserving tickers, years, and item IDs."""
    tokens = re.findall(r"[a-zA-Z0-9\$\%\.,]+", text.lower())
    cleaned: set[str] = set()
    for tok in tokens:
        t = tok.strip(".,")
        if not t or t in STOPWORDS:
            continue
        if len(t) >= 3 or any(ch.isdigit() for ch in t) or t.startswith("$") or t.endswith("%"):
            cleaned.add(t)
    return cleaned


def _extract_numeric_tokens(text: str) -> set[str]:
    """Extract normalized financial numbers (dollars, percentages, large digits)."""
    raw_nums = re.findall(r"\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?", text)
    nums: set[str] = set()
    for n in raw_nums:
        norm = n.replace("$", "").replace(",", "").replace("%", "").strip()
        # Ignore small standalone structural indices like single digits unless percentage
        if len(norm) >= 3 or "%" in n or "$" in n or "." in norm:
            nums.add(norm)
    return nums


def _is_refusal(answer: str) -> bool:
    lower = (answer or "").lower()
    return any(phrase in lower for phrase in REFUSAL_PHRASES)


def _doc_to_dict(doc: Any) -> Dict[str, Any]:
    if isinstance(doc, SearchResult):
        return doc.to_dict()
    if isinstance(doc, dict):
        return {
            "chunk_id": doc.get("chunk_id", ""),
            "text": doc.get("text", ""),
            "score": float(doc.get("score", 0.0)),
            "metadata": dict(doc.get("metadata", {})),
            "rank": int(doc.get("rank", 0)),
        }
    return {"chunk_id": "", "text": str(doc), "score": 0.0, "metadata": {}, "rank": 0}


class AgentNodes:
    """Container for LangGraph CRAG / Self-RAG node callables."""

    def __init__(
        self,
        retriever: BaseRetriever,
        reranker: Optional[Any] = None,
        generator: Optional[RAGGenerator] = None,
        model: str = GENERATION_MODEL,
        api_key: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
        pool_size: int = RETRIEVAL_POOL_SIZE,
        top_k: int = RERANK_TOP_K,
        use_reranker: bool = True,
        enable_web_search: bool = ENABLE_WEB_SEARCH_FALLBACK,
        min_relevant_docs: int = AGENT_MIN_RELEVANT_DOCS,
        relevance_ratio: float = AGENT_DOC_RELEVANCE_RATIO,
        tavily_max_results: int = TAVILY_MAX_RESULTS,
        use_llm_graders: bool = True,
        use_table_routing: bool = False,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator or RAGGenerator(prompt_version="v3_agentic", model=model, api_key=api_key)
        self.model = model
        self.api_key = GROQ_API_KEY if api_key is None else api_key
        self.tavily_api_key = TAVILY_API_KEY if tavily_api_key is None else tavily_api_key
        self.pool_size = pool_size
        self.top_k = top_k
        self.use_reranker = use_reranker
        self.enable_web_search = enable_web_search
        self.min_relevant_docs = min_relevant_docs
        self.relevance_ratio = relevance_ratio
        self.tavily_max_results = tavily_max_results
        self.use_llm_graders = use_llm_graders
        self.use_table_routing = use_table_routing

    def _call_llm_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Call Groq and parse JSON response. Returns (parsed_dict, used_mock)."""
        if not self.use_llm_graders or not self.api_key:
            return None, True

        try:
            from groq import Groq

            client = Groq(api_key=self.api_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
            parsed = extract_json_object(content)
            if parsed is not None:
                return parsed, False
            logger.warning(f"LLM returned non-JSON payload: {content[:160]}")
        except Exception as e:
            logger.warning(f"Agent LLM JSON call failed ({e}). Falling back to deterministic logic.")

        return None, True

    # ------------------------------------------------------------------
    # Node 1: Retrieve
    # ------------------------------------------------------------------
    def retrieve(self, state: RAGState) -> Dict[str, Any]:
        """Run hybrid retrieval (with optional reranking) for the active query."""
        query = state.get("active_query") or state["question"]
        company_filter = state.get("company_filter")
        filter_meta = {"company": company_filter.upper()} if company_filter else None

        pool_k = self.pool_size if (self.use_reranker and self.reranker is not None) else self.top_k
        candidates = self.retriever.retrieve(
            query=query,
            top_k=pool_k,
            filter_metadata=filter_meta,
        )

        if self.use_reranker and self.reranker is not None and candidates:
            final_results = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=self.top_k,
            )
        else:
            final_results = candidates[: self.top_k]

        # Dual-stream table RRF so CRAG uses the exact same table-aware retrieval
        # as RAGPipeline.retrieve() for single-hop quantitative queries.
        used_table_rrf = False
        if self.use_table_routing:
            from src.agents.multi_hop import is_tabular_metric_query

            if is_tabular_metric_query(query):
                table_filter = dict(filter_meta or {})
                table_filter["chunk_type"] = "table"
                table_hits = self.retriever.retrieve(
                    query=query,
                    top_k=self.top_k,
                    filter_metadata=table_filter,
                )
                if table_hits:
                    norm_table = [
                        h if isinstance(h, SearchResult) else SearchResult(**_doc_to_dict(h))
                        for h in table_hits
                    ]
                    norm_final = [
                        h if isinstance(h, SearchResult) else SearchResult(**_doc_to_dict(h))
                        for h in final_results
                    ]
                    final_results = reciprocal_rank_fusion([norm_table, norm_final], k=60)[: self.top_k]
                    used_table_rrf = True

        docs = [_doc_to_dict(r) for r in final_results]
        step_msg = f"retrieve(query='{query[:60]}', filter={company_filter}, table_rrf={used_table_rrf}, docs={len(docs)})"
        logger.debug(step_msg)
        return {
            "documents": docs,
            "steps": [step_msg],
        }

    # ------------------------------------------------------------------
    # Node 2: Grade Documents (CRAG Relevance Grader)
    # ------------------------------------------------------------------
    def _heuristic_grade_doc(
        self,
        question: str,
        doc_text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Deterministic metadata + lexical relevance grader for offline fallback."""
        meta = metadata or {}
        q_kw = _tokenize_keywords(question)
        meta_context = " ".join(
            str(meta.get(k, ""))
            for k in ("company", "filing_period", "section_title", "filing_type")
            if meta.get(k)
        )
        # Include common company full name alongside ticker metadata so queries like
        # "Microsoft total revenue" match chunks tagged company="MSFT".
        ticker_names = {"aapl": "apple", "msft": "microsoft", "tsla": "tesla"}
        doc_company = str(meta.get("company", "")).lower()
        if doc_company in ticker_names:
            meta_context += f" {ticker_names[doc_company]}"

        d_kw = _tokenize_keywords(f"{meta_context} {doc_text}")
        if not q_kw or not doc_text.strip():
            return {"relevant": False, "score": 0.0, "reason": "Empty query or document."}

        # Explicit cross-company mismatch penalty when question names a single target ticker
        q_lower = question.lower()
        mentioned_tickers = {
            t for t, aliases in (("aapl", ("aapl", "apple")), ("msft", ("msft", "microsoft")), ("tsla", ("tsla", "tesla")))
            if any(re.search(rf"\b{a}\b", q_lower) for a in aliases)
        }
        if len(mentioned_tickers) == 1 and doc_company in ticker_names and doc_company not in mentioned_tickers:
            return {
                "relevant": False,
                "score": 0.0,
                "reason": f"Company mismatch: question targets {sorted(mentioned_tickers)[0].upper()}, doc is {doc_company.upper()}.",
            }

        overlap = q_kw.intersection(d_kw)
        ratio = len(overlap) / max(1, len(q_kw))
        # Also compute body-only overlap so company metadata alone never passes an unrelated chunk
        body_kw = _tokenize_keywords(doc_text)
        body_overlap = q_kw.intersection(body_kw)
        has_body_signal = len(body_overlap) >= 1 and (
            len(body_overlap) >= 2 or any(len(tok) >= 5 for tok in body_overlap)
        )

        is_rel = has_body_signal and (ratio >= 0.35 or (len(overlap) >= 2 and ratio >= 0.25))
        return {
            "relevant": is_rel,
            "score": round(ratio, 4),
            "reason": f"Keyword overlap {len(overlap)}/{len(q_kw)} ({ratio:.2f}), body hits={len(body_overlap)}.",
        }

    def grade_single_document(
        self,
        question: str,
        doc_text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Grade a single (question, document) pair. Used by custom_metrics eval."""
        meta = metadata or {}
        excerpt = doc_text[:1500]
        header = f"Company={meta.get('company', 'Unknown')} Period={meta.get('filing_period', 'Unknown')} Section={meta.get('section_title', 'General')}"
        user_prompt = (
            f"Question: {question}\n\n"
            f"Document [0] ({header}):\n{excerpt}\n\n"
            "Grade document [0] for relevance to answering the question."
        )
        parsed, used_mock = self._call_llm_json(DOC_GRADER_SYSTEM, user_prompt, max_tokens=200)
        if parsed and isinstance(parsed.get("grades"), list) and parsed["grades"]:
            entry = parsed["grades"][0]
            relevant = bool(entry.get("relevant", False))
            return {
                "relevant": relevant,
                "score": 1.0 if relevant else 0.0,
                "reason": str(entry.get("reason", "")),
                "is_mock": False,
            }

        fallback = self._heuristic_grade_doc(question, doc_text, metadata=meta)
        fallback["is_mock"] = used_mock
        return fallback

    def grade_documents(self, state: RAGState) -> Dict[str, Any]:
        """Grade retrieved documents in one batched LLM call (with heuristic fallback)."""
        question = state["question"]
        docs = [_doc_to_dict(d) for d in state.get("documents", [])]

        if not docs:
            return {
                "graded_documents": [],
                "doc_grades": [],
                "retrieval_grade": "irrelevant",
                "steps": ["grade_documents(docs=0 -> irrelevant)"],
            }

        # Build batched prompt
        formatted_docs = []
        for idx, doc in enumerate(docs):
            meta = doc.get("metadata", {})
            header = (
                f"[{idx}] Company={meta.get('company', 'Unknown')} | "
                f"Period={meta.get('filing_period', 'Unknown')} | "
                f"Section={meta.get('section_title', 'General')}"
            )
            snippet = doc.get("text", "")[:900]
            formatted_docs.append(f"{header}\n{snippet}")

        user_prompt = (
            f"Question: {question}\n\n"
            f"Documents:\n" + "\n\n".join(formatted_docs)
        )
        parsed, used_mock = self._call_llm_json(DOC_GRADER_SYSTEM, user_prompt, max_tokens=512)

        grade_map: Dict[int, Dict[str, Any]] = {}
        if parsed and isinstance(parsed.get("grades"), list):
            for entry in parsed["grades"]:
                if isinstance(entry, dict) and "index" in entry:
                    try:
                        idx = int(entry["index"])
                        rel = bool(entry.get("relevant", False))
                        grade_map[idx] = {
                            "relevant": rel,
                            "score": 1.0 if rel else 0.0,
                            "reason": str(entry.get("reason", "")),
                            "is_mock": False,
                        }
                    except (TypeError, ValueError):
                        continue

        graded_docs: List[Dict[str, Any]] = []
        doc_grades: List[Dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            if idx in grade_map:
                g = grade_map[idx]
            else:
                g = self._heuristic_grade_doc(question, doc.get("text", ""), metadata=doc.get("metadata", {}))
                g["is_mock"] = True if used_mock or not grade_map else False

            doc_grades.append(
                {
                    "index": idx,
                    "chunk_id": doc.get("chunk_id", ""),
                    "relevant": g["relevant"],
                    "score": g["score"],
                    "reason": g["reason"],
                }
            )
            if g["relevant"]:
                graded_docs.append(doc)

        rel_count = len(graded_docs)
        required_for_relevant = max(
            self.min_relevant_docs,
            math.ceil(len(docs) * self.relevance_ratio),
        )
        if rel_count == 0:
            retrieval_grade = "irrelevant"
        elif rel_count >= required_for_relevant:
            retrieval_grade = "relevant"
        else:
            retrieval_grade = "partial"

        step_msg = f"grade_documents(relevant={rel_count}/{len(docs)} -> {retrieval_grade}, mock={used_mock})"
        logger.debug(step_msg)
        return {
            "graded_documents": graded_docs,
            "doc_grades": doc_grades,
            "retrieval_grade": retrieval_grade,
            "is_mock": bool(state.get("is_mock", False) or used_mock),
            "steps": [step_msg],
        }

    # ------------------------------------------------------------------
    # Node 3: Rewrite Query
    # ------------------------------------------------------------------
    def _heuristic_rewrite(self, question: str, attempt: int) -> str:
        """Deterministic SEC-terminology query rewrite when LLM is unavailable."""
        q = question.strip().rstrip("?")
        q_lower = q.lower()

        if "revenue" in q_lower and "net sales" not in q_lower:
            q = re.sub(r"\brevenues?\b", "total net sales revenue", q, flags=re.IGNORECASE)
        elif "sales" in q_lower and "revenue" not in q_lower:
            q = re.sub(r"\bsales\b", "net sales revenue", q, flags=re.IGNORECASE)
        elif "profit" in q_lower:
            q = re.sub(r"\bprofit\b", "operating income net income", q, flags=re.IGNORECASE)

        if attempt == 0:
            if "risk" in q_lower:
                return f"{q} Item 1A Risk Factors"
            if "cash" in q_lower or "balance" in q_lower or "debt" in q_lower or "assets" in q_lower:
                return f"{q} Consolidated Balance Sheets Item 8"
            return f"{q} Item 7 Management Discussion and Analysis Consolidated Statements"
        return f"{q} SEC 10-K GAAP filing disclosure"

    def rewrite_query(self, state: RAGState) -> Dict[str, Any]:
        """Reformulate active query for a stronger retrieval pass and increment retry_count."""
        question = state["question"]
        prev_rewrites = list(state.get("query_rewrites", []))
        retry_count = int(state.get("retry_count", 0))
        feedback = state.get("feedback", "")

        user_prompt = f"Original Question: {question}\n"
        if prev_rewrites:
            user_prompt += f"Previous rewrites (produce a distinct variant): {prev_rewrites}\n"
        if feedback:
            user_prompt += f"Reason for retry: {feedback}\n"

        parsed, used_mock = self._call_llm_json(
            QUERY_REWRITER_SYSTEM, user_prompt, max_tokens=150, temperature=0.2
        )
        rewritten = ""
        if parsed and isinstance(parsed.get("rewritten_query"), str):
            rewritten = parsed["rewritten_query"].strip()

        if not rewritten or rewritten in prev_rewrites or rewritten == state.get("active_query"):
            rewritten = self._heuristic_rewrite(question, retry_count)
            used_mock = True

        prev_rewrites.append(rewritten)
        new_retry = retry_count + 1
        step_msg = f"rewrite_query(retry={new_retry}, query='{rewritten[:60]}')"
        logger.debug(step_msg)
        return {
            "active_query": rewritten,
            "query_rewrites": prev_rewrites,
            "retry_count": new_retry,
            "is_mock": bool(state.get("is_mock", False) or used_mock),
            "steps": [step_msg],
        }

    # ------------------------------------------------------------------
    # Node 4: Web Search Fallback (Tavily)
    # ------------------------------------------------------------------
    def web_search(self, state: RAGState) -> Dict[str, Any]:
        """Run optional Tavily web search fallback and append snippets to context."""
        if not self.enable_web_search or not self.tavily_api_key:
            step_msg = "web_search(skipped: disabled or TAVILY_API_KEY missing)"
            logger.debug(step_msg)
            return {
                "search_used": False,
                "web_search_attempted": True,
                "steps": [step_msg],
            }

        query = state.get("active_query") or state["question"]
        company = state.get("company_filter")
        search_query = f"{company} {query} SEC 10-K" if company else f"{query} SEC filing"

        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=self.tavily_api_key)
            resp = client.search(
                query=search_query,
                max_results=self.tavily_max_results,
                search_depth="basic",
            )
            results = resp.get("results", []) if isinstance(resp, dict) else []
            web_docs: List[Dict[str, Any]] = []
            for idx, item in enumerate(results, 1):
                content = (item.get("content") or "").strip()
                if not content:
                    continue
                web_docs.append(
                    {
                        "chunk_id": f"web_{idx}_{abs(hash(item.get('url', str(idx)))) % 100000}",
                        "text": content,
                        "score": float(item.get("score", 0.5)),
                        "metadata": {
                            "company": company or "WEB",
                            "filing_period": "WEB",
                            "section_title": item.get("title", "Web Search Result"),
                            "source": item.get("url", ""),
                            "source_type": "web_search",
                        },
                        "rank": idx,
                    }
                )

            existing_graded = [_doc_to_dict(d) for d in state.get("graded_documents", [])]
            existing_all = [_doc_to_dict(d) for d in state.get("documents", [])]
            step_msg = f"web_search(query='{search_query[:50]}', added={len(web_docs)})"
            logger.debug(step_msg)
            return {
                "graded_documents": existing_graded + web_docs,
                "documents": existing_all + web_docs,
                "search_used": len(web_docs) > 0,
                "web_search_attempted": True,
                "steps": [step_msg],
            }
        except Exception as e:
            logger.warning(f"Tavily web search failed ({e}). Continuing without web snippets.")
            return {
                "search_used": False,
                "web_search_attempted": True,
                "steps": [f"web_search(error={type(e).__name__})"],
            }

    # ------------------------------------------------------------------
    # Node 5: Generate Answer
    # ------------------------------------------------------------------
    def generate(self, state: RAGState) -> Dict[str, Any]:
        """Generate a grounded financial answer from graded documents (and feedback if retrying)."""
        question = state["question"]
        graded_docs = [_doc_to_dict(d) for d in state.get("graded_documents", [])]
        feedback = state.get("feedback", "")

        gen_result = self.generator.generate(
            question=question,
            retrieved_context=graded_docs,
            feedback=feedback,
        )
        answer = gen_result["answer"]
        is_mock = bool(state.get("is_mock", False) or gen_result.get("is_mock", False))
        step_msg = f"generate(docs={len(graded_docs)}, mock={gen_result.get('is_mock', False)})"
        logger.debug(step_msg)
        return {
            "generation": answer,
            "is_mock": is_mock,
            "steps": [step_msg],
        }

    # ------------------------------------------------------------------
    # Node 6: Grade Hallucination (Self-RAG Grounding Check)
    # ------------------------------------------------------------------
    def _heuristic_hallucination_check(self, answer: str, context_text: str) -> Dict[str, Any]:
        """Deterministic grounding check emphasizing exact financial number fidelity."""
        if _is_refusal(answer):
            return {"grounded": True, "reason": "Explicit refusal is grounded."}
        if not context_text.strip():
            return {"grounded": False, "reason": "Non-refusal answer generated without context."}

        ans_nums = _extract_numeric_tokens(answer)
        ctx_nums = _extract_numeric_tokens(context_text)
        missing_nums = ans_nums - ctx_nums
        if missing_nums:
            return {
                "grounded": False,
                "reason": f"Unsupported numeric tokens not in context: {sorted(missing_nums)[:5]}",
            }

        ans_kw = _tokenize_keywords(answer)
        ctx_kw = _tokenize_keywords(context_text)
        overlap_ratio = len(ans_kw.intersection(ctx_kw)) / max(1, len(ans_kw))
        grounded = overlap_ratio >= 0.45
        return {
            "grounded": grounded,
            "reason": f"Lexical grounding overlap {overlap_ratio:.2f}.",
        }

    def grade_hallucination(self, state: RAGState) -> Dict[str, Any]:
        """Check whether the generated answer is fully grounded in context excerpts."""
        answer = state.get("generation", "")
        docs = [_doc_to_dict(d) for d in state.get("graded_documents", [])]
        context_text = "\n\n".join(d.get("text", "") for d in docs)

        if _is_refusal(answer):
            return {
                "hallucination_grade": "grounded",
                "feedback": "",
                "steps": ["grade_hallucination(grounded: explicit refusal)"],
            }

        user_prompt = (
            f"Context Excerpts:\n{context_text[:4000]}\n\n"
            f"Candidate Answer:\n{answer}"
        )
        parsed, used_mock = self._call_llm_json(HALLUCINATION_GRADER_SYSTEM, user_prompt, max_tokens=200)
        if parsed and "grounded" in parsed:
            grounded = bool(parsed["grounded"])
            reason = str(parsed.get("reason", ""))
        else:
            check = self._heuristic_hallucination_check(answer, context_text)
            grounded = check["grounded"]
            reason = check["reason"]

        grade = "grounded" if grounded else "hallucinated"
        feedback = "" if grounded else f"Remove unsupported claims/numbers: {reason}"
        step_msg = f"grade_hallucination({grade}, mock={used_mock})"
        logger.debug(step_msg)
        return {
            "hallucination_grade": grade,
            "feedback": feedback,
            "is_mock": bool(state.get("is_mock", False) or used_mock),
            "steps": [step_msg],
        }

    # ------------------------------------------------------------------
    # Node 7: Grade Answer Usefulness (Self-RAG Relevance Check)
    # ------------------------------------------------------------------
    def _heuristic_answer_check(self, question: str, answer: str, has_docs: bool) -> Dict[str, Any]:
        """Deterministic usefulness check."""
        if not answer or not answer.strip():
            return {"useful": False, "reason": "Empty answer."}
        if _is_refusal(answer):
            return {
                "useful": False if not has_docs else False,
                "reason": "Answer states information was not found.",
            }

        q_kw = _tokenize_keywords(question)
        a_kw = _tokenize_keywords(answer)
        overlap = len(q_kw.intersection(a_kw)) / max(1, len(q_kw))
        useful = overlap >= 0.25 or len(answer.strip()) >= 40
        return {
            "useful": useful,
            "reason": f"Question-answer keyword overlap {overlap:.2f}.",
        }

    def grade_answer(self, state: RAGState) -> Dict[str, Any]:
        """Check whether the grounded answer usefully answers the user's question."""
        question = state["question"]
        answer = state.get("generation", "")
        has_docs = bool(state.get("graded_documents"))

        user_prompt = f"Question: {question}\n\nCandidate Answer:\n{answer}"
        parsed, used_mock = self._call_llm_json(ANSWER_GRADER_SYSTEM, user_prompt, max_tokens=200)
        if parsed and "useful" in parsed:
            useful = bool(parsed["useful"])
            reason = str(parsed.get("reason", ""))
        else:
            check = self._heuristic_answer_check(question, answer, has_docs)
            useful = check["useful"]
            reason = check["reason"]

        grade = "useful" if useful else "not_useful"
        feedback = "" if useful else f"Answer did not fully address the question: {reason}"
        step_msg = f"grade_answer({grade}, mock={used_mock})"
        logger.debug(step_msg)
        return {
            "answer_grade": grade,
            "feedback": feedback,
            "is_mock": bool(state.get("is_mock", False) or used_mock),
            "steps": [step_msg],
        }

    # ------------------------------------------------------------------
    # Node 8: Retry Counter Bump (for Self-RAG regeneration loop)
    # ------------------------------------------------------------------
    def prepare_regeneration(self, state: RAGState) -> Dict[str, Any]:
        """Increment retry count before regenerating after hallucination detection."""
        new_retry = int(state.get("retry_count", 0)) + 1
        step_msg = f"prepare_regeneration(retry={new_retry})"
        logger.debug(step_msg)
        return {
            "retry_count": new_retry,
            "steps": [step_msg],
        }
