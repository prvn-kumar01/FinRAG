"""RAG Query endpoint (Phase 9)."""
from typing import Dict

from fastapi import APIRouter, HTTPException, Request

from api.models.request import QueryRequest
from api.models.response import QueryResponse, SafetySummary, SourceDocument
from config.settings import ALLOWED_COMPANIES
from src import logger
from src.pipeline.pipeline_config import PipelineConfig
from src.pipeline.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/api/v1", tags=["query"])


def _get_or_build_pipeline(request: Request, req: QueryRequest) -> RAGPipeline:
    """Reuse cached pipeline instance when preset/web settings match; else instantiate."""
    cache: Dict[str, RAGPipeline] = getattr(request.app.state, "pipelines", {})
    default_pipe = getattr(request.app.state, "pipeline", None)

    if (
        default_pipe is not None
        and req.preset == getattr(request.app.state, "default_preset", "full_pipeline")
        and req.enable_web_search is None
    ):
        return default_pipe

    cache_key = f"{req.preset}:web={req.enable_web_search}"
    if cache_key in cache:
        return cache[cache_key]

    overrides = {}
    if req.enable_web_search is not None:
        overrides["enable_web_search"] = req.enable_web_search
    cfg = PipelineConfig.from_preset(req.preset, **overrides)
    pipe = RAGPipeline(config=cfg)
    if not pipe.load_index():
        raise HTTPException(
            status_code=503,
            detail=f"Vector index '{cfg.collection_name}' is not available on disk.",
        )
    cache[cache_key] = pipe
    request.app.state.pipelines = cache
    return pipe


@router.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest, request: Request) -> QueryResponse:
    """Execute a tenant-safe query through the unified FinRAG pipeline."""
    if req.company is not None and req.company.strip().upper() not in ALLOWED_COMPANIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported company ticker '{req.company}'. Allowed: {ALLOWED_COMPANIES}",
        )

    pipeline = _get_or_build_pipeline(request, req)
    try:
        res = pipeline.query(
            question=req.question,
            company_filter=req.company.strip().upper() if req.company else None,
            top_k=req.top_k,
        )
    except Exception as e:
        logger.error(f"API /query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {type(e).__name__}")

    sources = [
        SourceDocument(
            chunk_id=c.get("chunk_id", ""),
            text=c.get("text", ""),
            score=float(c.get("score", 0.0)),
            rank=int(c.get("rank", idx)),
            metadata=c.get("metadata", {}),
        )
        for idx, c in enumerate(res.get("retrieved_chunks", []), 1)
    ]

    safety_data = res.get("safety", {})
    return QueryResponse(
        question=res["question"],
        sanitized_question=res.get("sanitized_question", res["question"]),
        answer=res["answer"],
        route=res.get("route", req.preset),
        preset=res.get("preset", req.preset),
        model=res.get("model", ""),
        prompt_version=res.get("prompt_version", ""),
        sources=sources,
        num_retrieved=res.get("num_retrieved", len(sources)),
        company_filter=res.get("company_filter"),
        retrieval_grade=res.get("retrieval_grade", ""),
        hallucination_grade=res.get("hallucination_grade", ""),
        answer_grade=res.get("answer_grade", ""),
        retry_count=int(res.get("retry_count", 0)),
        search_used=bool(res.get("search_used", False)),
        safety=SafetySummary(**safety_data) if isinstance(safety_data, dict) else SafetySummary(),
        steps=res.get("steps", []),
        estimated_input_tokens=int(res.get("estimated_input_tokens", 0)),
        estimated_output_tokens=int(res.get("estimated_output_tokens", 0)),
        estimated_cost_usd=float(res.get("estimated_cost_usd", 0.0)),
        latencies_ms=res.get("latencies_ms", {}),
        is_mock=bool(res.get("is_mock", False)),
    )
