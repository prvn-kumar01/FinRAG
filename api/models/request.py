"""Pydantic v2 request schemas for FinRAG-Eval Lab API (Phase 9)."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

PresetName = Literal["naive_baseline", "hybrid", "hybrid_rerank", "agentic", "full_pipeline"]


class QueryRequest(BaseModel):
    """Request body for POST /api/v1/query."""

    question: str = Field(..., min_length=3, max_length=2000, description="Financial question about SEC filings.")
    company: Optional[str] = Field(
        None,
        description="Optional authorized tenant ticker filter (AAPL, MSFT, or TSLA).",
    )
    preset: PresetName = Field(
        "full_pipeline",
        description="Pipeline preset tier.",
    )
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=20,
        description="Optional override for retrieved chunks per query/hop.",
    )
    enable_web_search: Optional[bool] = Field(
        None,
        description="Optional override for Tavily web search fallback.",
    )


class EvalRunRequest(BaseModel):
    """Request body for POST /api/v1/eval/run."""

    mode: Literal["safety_only", "fast", "full"] = Field(
        "safety_only",
        description="CI suite execution mode.",
    )
    noise_runs: int = Field(
        0,
        ge=0,
        le=10,
        description="Repeat retrieval N times (>=2) to measure 2-sigma noise floor.",
    )
