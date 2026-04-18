CREATE TABLE inference_audit_traces (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  system_id UUID NOT NULL,
  tenant_id TEXT NOT NULL,
  session_id TEXT,
  status TEXT NOT NULL DEFAULT 'processing' CHECK (status IN ('processing', 'completed', 'failed')),
  model_name TEXT NOT NULL,
  transcoder_set TEXT NOT NULL,
  prompt TEXT NOT NULL,
  trace_depth TEXT NOT NULL DEFAULT 'standard' CHECK (trace_depth IN ('lite', 'standard', 'full')),
  logit_targets JSONB,
  top_features JSONB,
  explanation TEXT,
  top_attribution_weight DECIMAL(8, 6),
  art13_compliant BOOLEAN DEFAULT true,
  graph_data JSONB,
  compute_time_ms INTEGER,
  error_message TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  completed_at TIMESTAMPTZ
);

CREATE TABLE inference_audit_hypotheses (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  trace_id UUID NOT NULL REFERENCES inference_audit_traces (id),
  tenant_id TEXT NOT NULL,
  interventions JSONB NOT NULL,
  baseline_top_tokens JSONB NOT NULL,
  intervened_top_tokens JSONB NOT NULL,
  top_deltas JSONB NOT NULL,
  generated_text TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_inference_audit_traces_system_created ON inference_audit_traces (system_id, created_at DESC);
CREATE INDEX idx_inference_audit_traces_tenant_status ON inference_audit_traces (tenant_id, status);
CREATE INDEX idx_inference_audit_traces_session_id ON inference_audit_traces (session_id) WHERE session_id IS NOT NULL;
CREATE INDEX idx_inference_audit_hypotheses_trace_id ON inference_audit_hypotheses (trace_id);

ALTER TABLE inference_audit_traces ENABLE ROW LEVEL SECURITY;
ALTER TABLE inference_audit_hypotheses ENABLE ROW LEVEL SECURITY;

CREATE POLICY inference_audit_traces_select ON inference_audit_traces
  FOR SELECT
  USING (tenant_id = current_setting('app.tenant_id', true));

CREATE POLICY inference_audit_traces_insert ON inference_audit_traces
  FOR INSERT
  WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

CREATE POLICY inference_audit_traces_update_status ON inference_audit_traces
  FOR UPDATE
  USING (
    tenant_id = current_setting('app.tenant_id', true)
    AND status = 'processing'
  )
  WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
    AND status IN ('completed', 'failed')
  );

CREATE POLICY inference_audit_hypotheses_select ON inference_audit_hypotheses
  FOR SELECT
  USING (tenant_id = current_setting('app.tenant_id', true));

CREATE POLICY inference_audit_hypotheses_insert ON inference_audit_hypotheses
  FOR INSERT
  WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
    AND EXISTS (
      SELECT 1
      FROM inference_audit_traces t
      WHERE t.id = trace_id
        AND t.tenant_id = current_setting('app.tenant_id', true)
    )
  );

