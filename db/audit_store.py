import os
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from psycopg2.extras import Json, RealDictCursor
from psycopg2.pool import ThreadedConnectionPool


class AuditStore:
    def __init__(self) -> None:
        dsn = os.environ["DATABASE_URL"]
        self._pool = ThreadedConnectionPool(2, 10, dsn)

    def _with_cursor(self, fn: Callable[[Any], Any]) -> Any:
        conn = self._pool.getconn()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                result = fn(cur)
            conn.commit()
            return result
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def close(self) -> None:
        p = getattr(self, "_pool", None)
        if p is not None:
            p.closeall()
            self._pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def create_trace(
        self,
        system_id,
        tenant_id,
        prompt,
        model_name,
        transcoder_set,
        trace_depth,
        session_id=None,
    ) -> str:
        trace_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc)

        def _run(cur):
            cur.execute(
                """
                INSERT INTO inference_audit_traces (
                    id, system_id, tenant_id, session_id, status,
                    model_name, transcoder_set, prompt, trace_depth, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    trace_id,
                    system_id,
                    tenant_id,
                    session_id,
                    "processing",
                    model_name,
                    transcoder_set,
                    prompt,
                    trace_depth,
                    created_at,
                ),
            )

        self._with_cursor(_run)
        return trace_id

    def complete_trace(
        self,
        trace_id,
        logit_targets,
        top_features,
        explanation,
        top_attribution_weight,
        graph_json,
        tenant_id,
        compute_time_ms,
    ) -> None:
        completed_at = datetime.now(timezone.utc)

        def _run(cur):
            cur.execute(
                """
                UPDATE inference_audit_traces
                SET status = %s,
                    logit_targets = %s,
                    top_features = %s,
                    explanation = %s,
                    top_attribution_weight = %s,
                    graph_data = %s,
                    compute_time_ms = %s,
                    completed_at = %s
                WHERE id = %s AND tenant_id = %s
                """,
                (
                    "completed",
                    Json(logit_targets),
                    Json(top_features),
                    explanation,
                    top_attribution_weight,
                    Json(graph_json),
                    compute_time_ms,
                    completed_at,
                    trace_id,
                    tenant_id,
                ),
            )

        self._with_cursor(_run)

    def fail_trace(self, trace_id, error_message) -> None:
        completed_at = datetime.now(timezone.utc)

        def _run(cur):
            cur.execute(
                """
                UPDATE inference_audit_traces
                SET status = %s, error_message = %s, completed_at = %s
                WHERE id = %s
                """,
                ("failed", error_message, completed_at, trace_id),
            )

        self._with_cursor(_run)

    def get_trace(self, trace_id, tenant_id) -> dict | None:
        def _run(cur):
            cur.execute(
                """
                SELECT * FROM inference_audit_traces
                WHERE id = %s AND tenant_id = %s
                LIMIT 1
                """,
                (trace_id, tenant_id),
            )
            return cur.fetchone()

        row = self._with_cursor(_run)
        if row is None:
            return None
        return dict(row)

    def list_traces(
        self,
        system_id,
        tenant_id,
        page=1,
        limit=20,
        session_id=None,
        status=None,
    ) -> tuple[list[dict], int]:
        offset = (page - 1) * limit
        conditions = ["system_id = %s", "tenant_id = %s"]
        params: list[Any] = [system_id, tenant_id]
        if session_id is not None:
            conditions.append("session_id = %s")
            params.append(session_id)
        if status is not None:
            conditions.append("status = %s")
            params.append(status)
        where_sql = " AND ".join(conditions)

        def _run(cur):
            cur.execute(
                f"""
                SELECT inference_audit_traces.*, COUNT(*) OVER() AS _total_count
                FROM inference_audit_traces
                WHERE {where_sql}
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                (*params, limit, offset),
            )
            return cur.fetchall()

        raw_rows = self._with_cursor(_run)
        if not raw_rows:
            return [], 0
        total = raw_rows[0]["_total_count"]
        rows: list[dict] = []
        for r in raw_rows:
            d = dict(r)
            d.pop("_total_count", None)
            rows.append(d)
        return rows, int(total)

    def get_graph_json(self, trace) -> dict | None:
        return trace.get("graph_data")

    def create_hypothesis(
        self,
        trace_id,
        tenant_id,
        interventions,
        baseline_top_tokens,
        intervened_top_tokens,
        top_deltas,
        generated_text=None,
    ) -> str:
        hypothesis_id = str(uuid.uuid4())

        def _run(cur):
            cur.execute(
                """
                INSERT INTO inference_audit_hypotheses (
                    id, trace_id, tenant_id, interventions,
                    baseline_top_tokens, intervened_top_tokens, top_deltas, generated_text
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    hypothesis_id,
                    trace_id,
                    tenant_id,
                    Json(interventions),
                    Json(baseline_top_tokens),
                    Json(intervened_top_tokens),
                    Json(top_deltas),
                    generated_text,
                ),
            )

        self._with_cursor(_run)
        return hypothesis_id
