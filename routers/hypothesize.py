import logging
import os
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from models.schemas import (
    HypothesizeRequest,
    HypothesizeResponse,
    TokenDelta,
    TokenProbability,
)
from services.circuit_tracer_service import run_intervention, validate_model_config
from db.audit_store import AuditStore

logger = logging.getLogger(__name__)

router = APIRouter()

_INTERNAL_SECRET = os.environ.get("INTERNAL_API_SECRET", "")


def require_internal_secret(x_internal_secret: str = Header(alias="X-Internal-Secret", default="")):
    if not _INTERNAL_SECRET or x_internal_secret != _INTERNAL_SECRET:
        raise HTTPException(status_code=401, detail="Invalid or missing internal secret")


def get_audit_store(request: Request) -> AuditStore:
    return request.app.state.audit_store


@router.post("/hypothesize", response_model=HypothesizeResponse)
async def create_hypothesis(
    req: HypothesizeRequest,
    _secret: None = Depends(require_internal_secret),
    store: AuditStore = Depends(get_audit_store),
):
    trace = store.get_trace(req.trace_id, req.tenant_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace not found")
    if trace["status"] != "completed":
        raise HTTPException(status_code=400, detail="Trace must be completed before running hypotheses")

    try:
        validate_model_config(trace["model_name"], trace["transcoder_set"])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    interventions_dicts = [i.model_dump() for i in req.interventions]

    try:
        result = run_intervention(
            prompt=trace["prompt"],
            interventions=interventions_dicts,
            model_name=trace["model_name"],
            transcoder_set=trace["transcoder_set"],
            generate=req.generate,
        )
    except Exception as exc:
        logger.exception("Intervention failed for trace %s", req.trace_id)
        raise HTTPException(status_code=500, detail=f"Intervention failed: {exc}")

    hypothesis_id = store.create_hypothesis(
        trace_id=req.trace_id,
        tenant_id=req.tenant_id,
        interventions=interventions_dicts,
        baseline_top_tokens=result["baseline_top_tokens"],
        intervened_top_tokens=result["intervened_top_tokens"],
        top_deltas=result["top_deltas"],
        generated_text=result.get("generated_text"),
    )

    return HypothesizeResponse(
        hypothesis_id=hypothesis_id,
        trace_id=req.trace_id,
        interventions_applied=len(req.interventions),
        baseline_top_tokens=[TokenProbability(**t) for t in result["baseline_top_tokens"]],
        intervened_top_tokens=[TokenProbability(**t) for t in result["intervened_top_tokens"]],
        top_deltas=[TokenDelta(**d) for d in result["top_deltas"]],
        generated_text=result.get("generated_text"),
        created_at=datetime.now(timezone.utc),
    )
