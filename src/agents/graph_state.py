"""State definitions for Phase 5 LangGraph Agentic RAG workflows.

Defines typed state dictionaries shared across CRAG, Self-RAG, and Multi-Hop
nodes, including an append-only execution trace for debugging and auditing.
"""
from operator import add
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class SubQueryResult(TypedDict, total=False):
    """Stores retrieval output for a single decomposed multi-hop sub-query."""

    sub_question: str
    company_filter: Optional[str]
    documents: List[Dict[str, Any]]
    num_docs: int


class RAGState(TypedDict, total=False):
    """LangGraph state schema for Corrective RAG (CRAG) and Self-RAG workflows.

    Attributes:
        question: Original user query.
        active_query: Current query used for retrieval (may be rewritten on retry).
        company_filter: Optional ticker filter (e.g., "AAPL", "MSFT", "TSLA").
        documents: Retrieved (and optionally filtered / web-augmented) context dicts.
        graded_documents: Subset of documents judged relevant by grade_documents.
        doc_grades: Per-document relevance grade records for diagnostics/evals.
        generation: Latest generated answer string.
        query_rewrites: History of rewritten queries generated during correction.
        retrieval_grade: Aggregate retrieval quality ("relevant" | "partial" | "irrelevant").
        hallucination_grade: Grounding check result ("grounded" | "hallucinated").
        answer_grade: Answer usefulness check result ("useful" | "not_useful").
        feedback: Corrective feedback passed back to the generator on retry.
        retry_count: Number of corrective retries attempted so far.
        max_retries: Hard cap on retries (clamped to <= 3 in graph routing).
        search_used: Whether web search fallback (Tavily) was invoked.
        is_mock: Whether generation or grading used deterministic offline fallback.
        sub_questions: Decomposed sub-queries when multi-hop path is invoked.
        sub_results: Per-sub-query retrieval results for multi-hop tracing.
        steps: Append-only execution trace of node transitions and routing decisions.
    """

    question: str
    active_query: str
    company_filter: Optional[str]
    documents: List[Dict[str, Any]]
    graded_documents: List[Dict[str, Any]]
    doc_grades: List[Dict[str, Any]]
    generation: str
    query_rewrites: List[str]
    retrieval_grade: str
    hallucination_grade: str
    answer_grade: str
    feedback: str
    retry_count: int
    max_retries: int
    search_used: bool
    web_search_attempted: bool
    is_mock: bool
    sub_questions: List[Dict[str, Any]]
    sub_results: List[SubQueryResult]
    steps: Annotated[List[str], add]


def make_initial_state(
    question: str,
    company_filter: Optional[str] = None,
    max_retries: int = 2,
) -> RAGState:
    """Construct a clean initial RAGState with safe retry bounds."""
    capped_retries = max(0, min(int(max_retries), 3))
    return RAGState(
        question=question,
        active_query=question,
        company_filter=company_filter.upper() if company_filter else None,
        documents=[],
        graded_documents=[],
        doc_grades=[],
        generation="",
        query_rewrites=[],
        retrieval_grade="",
        hallucination_grade="",
        answer_grade="",
        feedback="",
        retry_count=0,
        max_retries=capped_retries,
        search_used=False,
        web_search_attempted=False,
        is_mock=False,
        sub_questions=[],
        sub_results=[],
        steps=[],
    )
