from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class TraceDepth(str, Enum):
    lite = "lite"
    standard = "standard"
    full = "full"


class TraceStatus(str, Enum):
    processing = "processing"
    completed = "completed"
    failed = "failed"


class AttributionConfig(BaseModel):
    max_n_logits: int = 10
    desired_logit_prob: float = 0.95
    max_feature_nodes: int = 8192
    batch_size: int = 256
    node_threshold: float = 0.8
    edge_threshold: float = 0.98


class TraceRequest(BaseModel):
    system_id: str
    tenant_id: str
    prompt: str
    model_name: str = "google/gemma-2-2b"
    transcoder_set: str = "gemma"
    session_id: str | None = None
    trace_depth: TraceDepth = TraceDepth.standard
    attribution_config: AttributionConfig = Field(default_factory=AttributionConfig)


class InterventionItem(BaseModel):
    layer: int
    position: int
    feature_idx: int
    value: float


class HypothesizeRequest(BaseModel):
    trace_id: str
    tenant_id: str
    interventions: list[InterventionItem]
    generate: bool = False


class LogitTarget(BaseModel):
    token: str
    vocab_idx: int
    probability: float


class FeatureNode(BaseModel):
    node_id: str
    layer: int
    position: int
    feature_idx: int
    activation: float
    influence: float


class AttributionSummary(BaseModel):
    total_feature_nodes: int
    total_edges: int
    top_features: list[FeatureNode]
    graph_url: str | None = None


class TraceResponse(BaseModel):
    trace_id: str
    system_id: str
    tenant_id: str
    status: TraceStatus
    model_name: str
    transcoder_set: str
    prompt: str
    logit_targets: list[LogitTarget] | None = None
    attribution_summary: AttributionSummary | None = None
    explanation: str | None = None
    top_attribution_weight: float | None = None
    art13_compliant: bool = True
    trace_depth: TraceDepth
    compute_time_ms: int | None = None
    created_at: datetime
    completed_at: datetime | None = None


class AsyncTraceResponse(BaseModel):
    trace_id: str
    status: TraceStatus = TraceStatus.processing
    estimated_time_seconds: int = 60


class TokenProbability(BaseModel):
    token: str
    probability: float


class TokenDelta(BaseModel):
    token: str
    delta: float


class HypothesizeResponse(BaseModel):
    hypothesis_id: str
    trace_id: str
    interventions_applied: int
    baseline_top_tokens: list[TokenProbability]
    intervened_top_tokens: list[TokenProbability]
    top_deltas: list[TokenDelta]
    generated_text: str | None = None
    created_at: datetime


class TraceListItem(BaseModel):
    trace_id: str
    system_id: str
    status: TraceStatus
    model_name: str
    prompt: str
    explanation: str | None = None
    top_attribution_weight: float | None = None
    art13_compliant: bool
    trace_depth: TraceDepth
    created_at: datetime


class PaginatedTraces(BaseModel):
    traces: list[TraceListItem]
    page: int
    limit: int
    total: int


class ExportBundle(BaseModel):
    trace_id: str
    title: str
    system_id: str
    tenant_id: str
    model_name: str
    prompt: str
    logit_targets: list[LogitTarget]
    top_features: list[FeatureNode]
    explanation: str
    attribution_graph: dict | None = None
    art13_compliant: bool
    created_at: datetime
    exported_at: datetime
