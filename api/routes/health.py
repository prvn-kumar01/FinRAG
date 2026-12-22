"""Health check endpoint (Phase 9)."""
from fastapi import APIRouter, Request

from api.models.response import HealthResponse
from config.settings import ALLOWED_COMPANIES, ENVIRONMENT

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    index_ready = bool(getattr(request.app.state, "index_ready", False))
    default_preset = getattr(request.app.state, "default_preset", "full_pipeline")
    default_collection = getattr(request.app.state, "default_collection", "v3_table_fixed")
    return HealthResponse(
        status="ok",
        version="1.0.0",
        environment=ENVIRONMENT,
        default_preset=default_preset,
        default_collection=default_collection,
        index_ready=index_ready,
        allowed_companies=ALLOWED_COMPANIES,
    )
