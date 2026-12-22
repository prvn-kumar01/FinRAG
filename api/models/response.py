"""Pydantic v2 response schemas for FinRAG-Eval Lab API (Phase 9)."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SourceDocument(BaseModel):
    chunk_id: str = ""
    text: str = ""
    score: float = 0.0
    rank: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SafetySummary(BaseModel):
    enabled: bool = True
    input_blocked: bool = False
    blocked_reason: str = ""
    pii_redacted_input: bool = False
    pii_redacted_output: bool = False
    toxicity_blocked: bool = False
    isolated: bool = True
    events: List[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    question: str
    sanitized_question: str
    answer: str
    route: str
    preset: str
    model: str
    prompt_version: str
    sources: List[SourceDocument] = Field(default_factory=list)
    num_retrieved: int = 0
    company_filter: Optional[str] = None
    retrieval_grade: str = ""
    hallucination_grade: str = ""
    answer_grade: str = ""
    retry_count: int = 0
    search_used: bool = False
    safety: SafetySummary
    steps: List[str] = Field(default_factory=list)
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latencies_ms: Dict[str, float] = Field(default_factory=dict)
    is_mock: bool = False


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    default_preset: str
    default_collection: str
    index_ready: bool
    allowed_companies: List[str]


class EvalRunResponse(BaseModel):
    verdict: str
    mode: str
    exit_code: int
    passed_count: int
    review_count: int
    block_count: int
    timestamp: str
    checks: List[Dict[str, Any]] = Field(default_factory=list)
    ops_summary: Dict[str, Any] = Field(default_factory=dict)
