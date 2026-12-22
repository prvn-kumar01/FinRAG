"""FastAPI route modules."""
from api.routes.eval import router as eval_router
from api.routes.health import router as health_router
from api.routes.query import router as query_router

__all__ = ["health_router", "query_router", "eval_router"]
