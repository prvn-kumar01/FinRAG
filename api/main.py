"""FastAPI application entrypoint for FinRAG-Eval Lab (Phase 9 — MVP-3)."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from api.routes import eval_router, health_router, query_router
from src import logger
from src.pipeline.pipeline_config import PipelineConfig
from src.pipeline.rag_pipeline import RAGPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize default full_pipeline and warm Presidio NER on startup."""
    default_preset = "full_pipeline"
    cfg = PipelineConfig.from_preset(default_preset)
    app.state.default_preset = default_preset
    app.state.default_collection = cfg.collection_name
    app.state.pipelines = {}

    try:
        pipeline = RAGPipeline(config=cfg)
        ready = pipeline.load_index()
        # Warm-load Presidio + spaCy so the first /api/v1/query avoids cold-start latency.
        if pipeline.safety_guard is not None:
            backend = pipeline.safety_guard.pii_detector.backend
            logger.info(f"Preloaded PII detector backend: {backend}")
        app.state.pipeline = pipeline if ready else None
        app.state.index_ready = ready
        if ready:
            logger.info(f"API startup complete: loaded '{cfg.collection_name}' ({default_preset}).")
        else:
            logger.warning(f"API started without vector index '{cfg.collection_name}'.")
    except Exception as e:
        logger.warning(f"API startup could not preload pipeline ({e}).")
        app.state.pipeline = None
        app.state.index_ready = False

    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="FinRAG-Eval Lab API",
        description=(
            "Production-grade multi-tenant Advanced RAG API for SEC 10-K/10-Q filings "
            "(AAPL, MSFT, TSLA) with Hybrid Search, Dual-Stream Table RRF, CRAG/Self-RAG, "
            "Multi-Hop decomposition, Presidio PII redaction, and CI regression gating."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(query_router)
    app.include_router(eval_router)

    @app.get("/", include_in_schema=False)
    def serve_dashboard():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
