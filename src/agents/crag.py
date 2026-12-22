"""Corrective RAG (CRAG) + Self-RAG LangGraph state machine.

Graph topology (when both CRAG and Self-RAG are enabled):

    START -> retrieve -> grade_documents
        |-- relevant                         -> generate
        |-- partial (web enabled, not tried) -> web_search -> generate
        |-- irrelevant / partial (retries)   -> rewrite_query -> retrieve (loop)
        |-- retries exhausted                -> web_search (if enabled) | generate

    generate -> grade_hallucination (when enable_self_rag=True)
        |-- grounded                         -> grade_answer
        |-- hallucinated (retries remaining) -> prepare_regeneration -> generate
        |-- hallucinated (retries exhausted) -> END

    grade_answer
        |-- useful                           -> END
        |-- not_useful (retries remaining)   -> rewrite_query -> retrieve (loop)
        |-- not_useful (retries exhausted)   -> END
"""
from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph

from config.settings import (
    AGENT_MAX_RETRIES,
    ENABLE_WEB_SEARCH_FALLBACK,
    RERANK_TOP_K,
    RETRIEVAL_POOL_SIZE,
)
from src import logger
from src.agents.graph_state import RAGState, make_initial_state
from src.agents.nodes import AgentNodes
from src.generation.generator import RAGGenerator
from src.retrieval.base_retriever import BaseRetriever


def build_crag_graph(
    nodes: AgentNodes,
    enable_self_rag: bool = True,
    enable_web_search: bool = ENABLE_WEB_SEARCH_FALLBACK,
):
    """Compile and return a LangGraph StateGraph for CRAG (and optional Self-RAG)."""
    workflow = StateGraph(RAGState)

    # Register nodes
    workflow.add_node("retrieve", nodes.retrieve)
    workflow.add_node("grade_documents", nodes.grade_documents)
    workflow.add_node("rewrite_query", nodes.rewrite_query)
    workflow.add_node("web_search", nodes.web_search)
    workflow.add_node("generate", nodes.generate)

    if enable_self_rag:
        workflow.add_node("grade_hallucination", nodes.grade_hallucination)
        workflow.add_node("grade_answer", nodes.grade_answer)
        workflow.add_node("prepare_regeneration", nodes.prepare_regeneration)

    # Entry flow
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    def decide_after_grading(state: RAGState) -> str:
        grade = state.get("retrieval_grade", "irrelevant")
        retry_count = int(state.get("retry_count", 0))
        max_retries = min(int(state.get("max_retries", AGENT_MAX_RETRIES)), 3)
        search_used = bool(state.get("search_used", False))

        if grade == "relevant":
            return "generate"

        # If partial evidence already exists and web search hasn't been tried, augment first
        if grade == "partial" and enable_web_search and not search_used and nodes.tavily_api_key:
            return "web_search"

        # Otherwise rewrite and re-retrieve local SEC filings if retry budget remains
        if retry_count < max_retries:
            return "rewrite_query"

        # Retries exhausted: try web search once before generating if enabled and available
        if enable_web_search and not search_used and nodes.tavily_api_key:
            return "web_search"

        return "generate"

    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "web_search": "web_search",
        },
    )

    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("web_search", "generate")

    if not enable_self_rag:
        workflow.add_edge("generate", END)
    else:
        workflow.add_edge("generate", "grade_hallucination")

        def decide_after_hallucination(state: RAGState) -> str:
            h_grade = state.get("hallucination_grade", "grounded")
            retry_count = int(state.get("retry_count", 0))
            max_retries = min(int(state.get("max_retries", AGENT_MAX_RETRIES)), 3)

            if h_grade == "grounded":
                return "grade_answer"
            if retry_count < max_retries:
                return "prepare_regeneration"
            return "end"

        workflow.add_conditional_edges(
            "grade_hallucination",
            decide_after_hallucination,
            {
                "grade_answer": "grade_answer",
                "prepare_regeneration": "prepare_regeneration",
                "end": END,
            },
        )
        workflow.add_edge("prepare_regeneration", "generate")

        def decide_after_answer_grade(state: RAGState) -> str:
            a_grade = state.get("answer_grade", "useful")
            retry_count = int(state.get("retry_count", 0))
            max_retries = min(int(state.get("max_retries", AGENT_MAX_RETRIES)), 3)
            search_used = bool(state.get("search_used", False))

            if a_grade == "useful":
                return "end"
            if retry_count < max_retries:
                return "rewrite_query"
            if enable_web_search and not search_used and nodes.tavily_api_key:
                return "web_search"
            return "end"

        workflow.add_conditional_edges(
            "grade_answer",
            decide_after_answer_grade,
            {
                "end": END,
                "rewrite_query": "rewrite_query",
                "web_search": "web_search",
            },
        )

    return workflow.compile()


class CRAGWorkflow:
    """High-level wrapper around the compiled CRAG / Self-RAG LangGraph."""

    def __init__(
        self,
        retriever: BaseRetriever,
        reranker: Optional[Any] = None,
        generator: Optional[RAGGenerator] = None,
        enable_self_rag: bool = True,
        enable_web_search: bool = ENABLE_WEB_SEARCH_FALLBACK,
        pool_size: int = RETRIEVAL_POOL_SIZE,
        top_k: int = RERANK_TOP_K,
        use_reranker: bool = True,
        max_retries: int = AGENT_MAX_RETRIES,
        use_llm_graders: bool = True,
        api_key: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
    ):
        self.enable_self_rag = enable_self_rag
        self.enable_web_search = enable_web_search
        self.max_retries = max(0, min(int(max_retries), 3))

        self.nodes = AgentNodes(
            retriever=retriever,
            reranker=reranker,
            generator=generator,
            pool_size=pool_size,
            top_k=top_k,
            use_reranker=use_reranker,
            enable_web_search=enable_web_search,
            use_llm_graders=use_llm_graders,
            api_key=api_key,
            tavily_api_key=tavily_api_key,
        )
        self.graph = build_crag_graph(
            nodes=self.nodes,
            enable_self_rag=enable_self_rag,
            enable_web_search=enable_web_search,
        )

    def run(
        self,
        question: str,
        company_filter: Optional[str] = None,
        max_retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute the CRAG/Self-RAG graph and return the final state dict."""
        retries = self.max_retries if max_retries is None else max(0, min(int(max_retries), 3))
        initial_state = make_initial_state(
            question=question,
            company_filter=company_filter,
            max_retries=retries,
        )
        logger.debug(
            f"Running CRAGWorkflow(self_rag={self.enable_self_rag}, web={self.enable_web_search}, max_retries={retries})"
        )
        final_state = self.graph.invoke(initial_state, config={"recursion_limit": 20})
        return dict(final_state)
