"""Configurable pipeline specification for unified FinRAG-Eval Lab (Phase 7).

Provides granular feature toggles and named presets corresponding to each
architecture tier benchmarked across Phases 2 through 7.
"""
from dataclasses import asdict, dataclass
from typing import Any, Dict, Literal

from config.settings import (
    AGENT_MAX_RETRIES,
    AGENT_TOP_K_PER_HOP,
    DEFAULT_TOP_K,
    ENABLE_PII_REDACTION,
    ENABLE_SCOPE_GUARD,
    ENABLE_TOXICITY_GUARD,
    ENABLE_WEB_SEARCH_FALLBACK,
    RERANK_TOP_K,
    RETRIEVAL_POOL_SIZE,
)

RetrievalMode = Literal["dense", "bm25", "hybrid"]


@dataclass
class PipelineConfig:
    """Toggle configuration for the unified RAGPipeline orchestrator."""

    name: str = "full_pipeline"
    collection_name: str = "v3_table_fixed"
    retrieval_mode: RetrievalMode = "hybrid"

    # Candidate pooling, query transforms & reranking (Phases 3-4)
    pool_size: int = RETRIEVAL_POOL_SIZE
    top_k: int = RERANK_TOP_K
    top_k_per_hop: int = AGENT_TOP_K_PER_HOP
    use_hyde: bool = False
    use_multi_query: bool = False
    use_reranker: bool = True
    use_table_routing: bool = True

    # Agentic RAG (Phase 5)
    use_agentic_crag: bool = True
    enable_self_rag: bool = True
    enable_multi_hop: bool = True
    enable_web_search: bool = ENABLE_WEB_SEARCH_FALLBACK
    max_retries: int = AGENT_MAX_RETRIES
    use_llm_graders: bool = True

    # Multi-tenant safety & guardrails (Phase 6)
    enable_safety: bool = True
    enable_scope_guard: bool = ENABLE_SCOPE_GUARD
    enable_pii_redaction: bool = ENABLE_PII_REDACTION
    enable_toxicity_guard: bool = ENABLE_TOXICITY_GUARD

    # Generation
    prompt_version: str = "v3_agentic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "PipelineConfig":
        """Instantiate a named architecture tier preset with optional overrides."""
        key = preset.strip().lower()
        presets: Dict[str, Dict[str, Any]] = {
            "naive_baseline": {
                "name": "naive_baseline",
                "collection_name": "v1_naive",
                "retrieval_mode": "dense",
                "pool_size": DEFAULT_TOP_K,
                "top_k": DEFAULT_TOP_K,
                "use_hyde": False,
                "use_multi_query": False,
                "use_reranker": False,
                "use_table_routing": False,
                "use_agentic_crag": False,
                "enable_self_rag": False,
                "enable_multi_hop": False,
                "enable_web_search": False,
                "use_llm_graders": False,
                "enable_safety": False,
                "enable_scope_guard": False,
                "enable_pii_redaction": False,
                "enable_toxicity_guard": False,
                "prompt_version": "v1_baseline",
            },
            "hybrid": {
                "name": "hybrid",
                "collection_name": "v2_hybrid",
                "retrieval_mode": "hybrid",
                "pool_size": DEFAULT_TOP_K,
                "top_k": DEFAULT_TOP_K,
                "use_hyde": False,
                "use_multi_query": False,
                "use_reranker": False,
                "use_table_routing": False,
                "use_agentic_crag": False,
                "enable_self_rag": False,
                "enable_multi_hop": False,
                "enable_web_search": False,
                "use_llm_graders": False,
                "enable_safety": False,
                "enable_scope_guard": False,
                "enable_pii_redaction": False,
                "enable_toxicity_guard": False,
                "prompt_version": "v1_baseline",
            },
            "hybrid_rerank": {
                "name": "hybrid_rerank",
                "collection_name": "v2_hybrid",
                "retrieval_mode": "hybrid",
                "pool_size": RETRIEVAL_POOL_SIZE,
                "top_k": RERANK_TOP_K,
                "use_hyde": False,
                "use_multi_query": False,
                "use_reranker": True,
                "use_table_routing": False,
                "use_agentic_crag": False,
                "enable_self_rag": False,
                "enable_multi_hop": False,
                "enable_web_search": False,
                "use_llm_graders": False,
                "enable_safety": False,
                "enable_scope_guard": False,
                "enable_pii_redaction": False,
                "enable_toxicity_guard": False,
                "prompt_version": "v2_enhanced",
            },
            "agentic": {
                "name": "agentic",
                "collection_name": "v3_table_fixed",
                "retrieval_mode": "hybrid",
                "pool_size": RETRIEVAL_POOL_SIZE,
                "top_k": RERANK_TOP_K,
                "top_k_per_hop": AGENT_TOP_K_PER_HOP,
                "use_hyde": False,
                "use_multi_query": False,
                "use_reranker": True,
                "use_table_routing": False,
                "use_agentic_crag": True,
                "enable_self_rag": True,
                "enable_multi_hop": True,
                "enable_web_search": False,
                "use_llm_graders": True,
                "enable_safety": False,
                "enable_scope_guard": False,
                "enable_pii_redaction": False,
                "enable_toxicity_guard": False,
                "prompt_version": "v3_agentic",
            },
            "full_pipeline": {
                "name": "full_pipeline",
                "collection_name": "v3_table_fixed",
                "retrieval_mode": "hybrid",
                "pool_size": RETRIEVAL_POOL_SIZE,
                "top_k": RERANK_TOP_K,
                "top_k_per_hop": AGENT_TOP_K_PER_HOP,
                "use_hyde": False,
                "use_multi_query": False,
                "use_reranker": True,
                "use_table_routing": True,
                "use_agentic_crag": True,
                "enable_self_rag": True,
                "enable_multi_hop": True,
                "enable_web_search": ENABLE_WEB_SEARCH_FALLBACK,
                "use_llm_graders": True,
                "enable_safety": True,
                "enable_scope_guard": ENABLE_SCOPE_GUARD,
                "enable_pii_redaction": ENABLE_PII_REDACTION,
                "enable_toxicity_guard": ENABLE_TOXICITY_GUARD,
                "prompt_version": "v3_agentic",
            },
        }
        if key not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Valid presets: {sorted(presets)}")

        params = dict(presets[key])
        params.update(overrides)
        return cls(**params)
