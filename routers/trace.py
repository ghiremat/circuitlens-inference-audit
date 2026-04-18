import logging
import os
import time
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request

from models.schemas import (
    AsyncTraceResponse,
    AttributionSummary,
    ExportBundle,
    FeatureNode,
    LogitTarget,
    PaginatedTraces,
    TraceDepth,
    TraceListItem,
    TraceRequest,
    TraceResponse,
    TraceStatus,
)
from services.circuit_tracer_service import run_attribution, validate_model_config
from services.explanation_service import generate_explanation
from db.audit_store import AuditStore

logger = logging.getLogger(__name__)

router = APIRouter()

_INTERNAL_SECRET = os.environ.get("INTERNAL_API_SECRET", "")


def require_internal_secret(x_internal_secret: str = Header(alias="X-Internal-Secret", default="")):
    if not _INTERNAL_SECRET or x_internal_secret != _INTERNAL_SECRET:
        raise HTTPException(status_code=401, detail="Invalid or missing internal secret")


def get_audit_store(request: Request) -> AuditStore:
    return request.app.state.audit_store


def _build_trace_response(row: dict) -> TraceResponse:
    top_features_raw = row.get("top_features") or []
    top_features = []
    for f in top_features_raw:
        top_features.append(FeatureNode(
            node_id=f.get("node_id", ""),
            layer=f.get("layer", 0),
            position=f.get("position", 0) if "position" in f else f.get("pos", 0),
            feature_idx=f.get("feature_idx", 0),
            activation=f.get("activation", 0.0),
            influence=f.get("influence", 0.0),
        ))

    logit_targets_raw = row.get("logit_targets") or []
    logit_targets = [LogitTarget(**lt) for lt in logit_targets_raw] if logit_targets_raw else None

    attribution_summary = None
    if row.get("status") == "completed" and top_features:
        attribution_summary = AttributionSummary(
            total_feature_nodes=len(top_features),
            total_edges=0,
            top_features=top_features,
            graph_url=None,
        )

    return TraceResponse(
        trace_id=row["id"],
        system_id=row["system_id"],
        tenant_id=row["tenant_id"],
        status=TraceStatus(row["status"]),
        model_name=row["model_name"],
        transcoder_set=row["transcoder_set"],
        prompt=row["prompt"],
        logit_targets=logit_targets,
        attribution_summary=attribution_summary,
        explanation=row.get("explanation"),
        top_attribution_weight=row.get("top_attribution_weight"),
        art13_compliant=row.get("art13_compliant", True),
        trace_depth=TraceDepth(row["trace_depth"]),
        compute_time_ms=row.get("compute_time_ms"),
        created_at=row["created_at"],
        completed_at=row.get("completed_at"),
    )


async def _run_trace_pipeline(
    trace_id: str,
    req: TraceRequest,
    store: AuditStore,
):
    t0 = time.time()
    try:
        config = req.attribution_config
        result = run_attribution(
            prompt=req.prompt,
            model_name=req.model_name,
            transcoder_set=req.transcoder_set,
            max_n_logits=config.max_n_logits,
            desired_logit_prob=config.desired_logit_prob,
            max_feature_nodes=config.max_feature_nodes,
            batch_size=config.batch_size,
            node_threshold=config.node_threshold,
            edge_threshold=config.edge_threshold,
        )

        explanation = await generate_explanation(
            prompt=req.prompt,
            logit_targets=result["logit_targets"],
            top_features=result["top_features"],
            top_attribution_weight=result["top_attribution_weight"],
        )

        compute_time_ms = int((time.time() - t0) * 1000)

        graph_json = {"nodes": result["nodes"], "edges": result["edges"]}

        store.complete_trace(
            trace_id=trace_id,
            logit_targets=result["logit_targets"],
            top_features=result["top_features"],
            explanation=explanation,
            top_attribution_weight=result["top_attribution_weight"],
            graph_json=graph_json,
            tenant_id=req.tenant_id,
            compute_time_ms=compute_time_ms,
        )
        return result, explanation, compute_time_ms

    except Exception as exc:
        logger.exception("Trace pipeline failed for %s", trace_id)
        store.fail_trace(trace_id, str(exc))
        raise


@router.post("/trace", response_model=TraceResponse)
async def create_trace_sync(
    req: TraceRequest,
    _secret: None = Depends(require_internal_secret),
    store: AuditStore = Depends(get_audit_store),
):
    try:
        validate_model_config(req.model_name, req.transcoder_set)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    trace_id = store.create_trace(
        system_id=req.system_id,
        tenant_id=req.tenant_id,
        prompt=req.prompt,
        model_name=req.model_name,
        transcoder_set=req.transcoder_set,
        trace_depth=req.trace_depth.value,
        session_id=req.session_id,
    )

    try:
        result, explanation, compute_time_ms = await _run_trace_pipeline(trace_id, req, store)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Trace failed: {exc}")

    top_features = [FeatureNode(**f) for f in result["top_features"]]

    return TraceResponse(
        trace_id=trace_id,
        system_id=req.system_id,
        tenant_id=req.tenant_id,
        status=TraceStatus.completed,
        model_name=req.model_name,
        transcoder_set=req.transcoder_set,
        prompt=req.prompt,
        logit_targets=[LogitTarget(**lt) for lt in result["logit_targets"]],
        attribution_summary=AttributionSummary(
            total_feature_nodes=result["total_feature_nodes"],
            total_edges=result["total_edges"],
            top_features=top_features,
        ),
        explanation=explanation,
        top_attribution_weight=result["top_attribution_weight"],
        trace_depth=req.trace_depth,
        compute_time_ms=compute_time_ms,
        created_at=datetime.now(timezone.utc),
        completed_at=datetime.now(timezone.utc),
    )


@router.post("/trace/async", response_model=AsyncTraceResponse)
async def create_trace_async(
    req: TraceRequest,
    background_tasks: BackgroundTasks,
    _secret: None = Depends(require_internal_secret),
    store: AuditStore = Depends(get_audit_store),
):
    try:
        validate_model_config(req.model_name, req.transcoder_set)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    trace_id = store.create_trace(
        system_id=req.system_id,
        tenant_id=req.tenant_id,
        prompt=req.prompt,
        model_name=req.model_name,
        transcoder_set=req.transcoder_set,
        trace_depth=req.trace_depth.value,
        session_id=req.session_id,
    )

    async def _worker():
        try:
            await _run_trace_pipeline(trace_id, req, store)
        except Exception:
            pass

    background_tasks.add_task(_worker)

    estimate = {"lite": 15, "standard": 60, "full": 120}

    return AsyncTraceResponse(
        trace_id=trace_id,
        estimated_time_seconds=estimate.get(req.trace_depth.value, 60),
    )


@router.get("/traces/{trace_id}/status", response_model=TraceResponse)
async def get_trace_status(
    trace_id: str,
    x_tenant_id: str = Header(alias="X-Tenant-Id"),
    _secret: None = Depends(require_internal_secret),
    store: AuditStore = Depends(get_audit_store),
):
    row = store.get_trace(trace_id, x_tenant_id)
    if not row:
        raise HTTPException(status_code=404, detail="Trace not found")
    return _build_trace_response(row)


@router.get("/traces/{trace_id}/export", response_model=ExportBundle)
async def export_trace(
    trace_id: str,
    x_tenant_id: str = Header(alias="X-Tenant-Id"),
    _secret: None = Depends(require_internal_secret),
    store: AuditStore = Depends(get_audit_store),
):
    row = store.get_trace(trace_id, x_tenant_id)
    if not row:
        raise HTTPException(status_code=404, detail="Trace not found")
    if row["status"] != "completed":
        raise HTTPException(status_code=400, detail="Trace not yet completed")

    graph = store.get_graph_json(row)
    top_features_raw = row.get("top_features") or []
    top_features = [FeatureNode(
        node_id=f.get("node_id", ""),
        layer=f.get("layer", 0),
        position=f.get("position", 0) if "position" in f else f.get("pos", 0),
        feature_idx=f.get("feature_idx", 0),
        activation=f.get("activation", 0.0),
        influence=f.get("influence", 0.0),
    ) for f in top_features_raw]

    logit_targets = [LogitTarget(**lt) for lt in (row.get("logit_targets") or [])]

    return ExportBundle(
        trace_id=trace_id,
        title=f"Art. 13 Trace Report — {row['model_name']}",
        system_id=row["system_id"],
        tenant_id=row["tenant_id"],
        model_name=row["model_name"],
        prompt=row["prompt"],
        logit_targets=logit_targets,
        top_features=top_features,
        explanation=row.get("explanation", ""),
        attribution_graph=graph,
        art13_compliant=row.get("art13_compliant", True),
        created_at=row["created_at"],
        exported_at=datetime.now(timezone.utc),
    )


@router.get("/traces/{system_id}", response_model=PaginatedTraces)
async def list_system_traces(
    system_id: str,
    x_tenant_id: str = Header(alias="X-Tenant-Id"),
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    session_id: str | None = Query(None),
    status: str | None = Query(None),
    _secret: None = Depends(require_internal_secret),
    store: AuditStore = Depends(get_audit_store),
):
    rows, total = store.list_traces(
        system_id=system_id,
        tenant_id=x_tenant_id,
        page=page,
        limit=limit,
        session_id=session_id,
        status=status,
    )
    traces = [
        TraceListItem(
            trace_id=r["id"],
            system_id=r["system_id"],
            status=TraceStatus(r["status"]),
            model_name=r["model_name"],
            prompt=r["prompt"],
            explanation=r.get("explanation"),
            top_attribution_weight=r.get("top_attribution_weight"),
            art13_compliant=r.get("art13_compliant", True),
            trace_depth=TraceDepth(r["trace_depth"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]
    return PaginatedTraces(traces=traces, page=page, limit=limit, total=total)
