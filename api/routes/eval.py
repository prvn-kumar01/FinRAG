"""Evaluation suite endpoints (Phase 9)."""
import json
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from api.models.request import EvalRunRequest
from api.models.response import EvalRunResponse
from config.settings import RESULTS_DIR
from evals.harness.run_suite import run_eval_suite

router = APIRouter(prefix="/api/v1/eval", tags=["eval"])


@router.get("/latest")
def get_latest_eval() -> Dict[str, Any]:
    """Return latest saved CI suite JSON (or Phase 7 benchmark summary if suite has not run yet)."""
    for candidate in ("ci_suite_latest.json", "phase7_full_pipeline.json"):
        path = RESULTS_DIR / candidate
        if path.exists():
            return {"source": candidate, "report": json.loads(path.read_text(encoding="utf-8"))}
    raise HTTPException(status_code=404, detail="No evaluation reports found.")


@router.post("/run", response_model=EvalRunResponse)
def trigger_eval_run(req: EvalRunRequest) -> EvalRunResponse:
    """Trigger the CI evaluation harness (safety_only, fast, or full)."""
    try:
        res = run_eval_suite(mode=req.mode, noise_runs=req.noise_runs)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {type(e).__name__}: {e}")

    return EvalRunResponse(
        verdict=res["verdict"],
        mode=res["mode"],
        exit_code=res["exit_code"],
        passed_count=res["passed_count"],
        review_count=res["review_count"],
        block_count=res["block_count"],
        timestamp=res["timestamp"],
        checks=res["checks"],
        ops_summary=res["ops_summary"],
    )
