"""
Phase 66: Automated Runbook Recommender & Remediation Playbook Engine.

Maps Phase 65 postmortem / SLA breach records to prioritized remediation
playbooks, estimated recovery windows, and verification commands.
"""

from __future__ import annotations

import threading
import time
from typing import Any

_SEVERITY_WEIGHT: dict[str, int] = {
    "critical": 3,
    "warning": 2,
    "info": 1,
}

_PLAYBOOK_CATALOG: list[dict[str, Any]] = [
    {
        "runbook_id": "rb-latency-p95",
        "title": "Mitigate p95 Retrieval Latency Spike",
        "metric_keywords": ("latency", "p95", "p99", "timeout", "slow"),
        "severity_floor": "warning",
        "estimated_mttr_seconds": 300,
        "steps": [
            "Inspect /v1/rag/v2/observability for bottleneck stage (retrieval vs compression).",
            "Temporarily reduce top_k or enable semantic cache warmup for hot tenants.",
            "Trigger canary rollback if p95 regression ratio exceeds 1.25x baseline.",
        ],
    },
    {
        "runbook_id": "rb-grounding-drift",
        "title": "Remediate Citation Overlap & Grounding Drift",
        "metric_keywords": (
            "grounding",
            "faithfulness",
            "overlap",
            "citation",
            "drift",
            "hallucination",
        ),
        "severity_floor": "warning",
        "estimated_mttr_seconds": 600,
        "steps": [
            "Run /v1/rag/drift/check against the latest live query window.",
            "Compare shadow-traffic replay diffs via /v1/rag/replay/run.",
            "Recalibrate embedding baseline or tighten MMR lambda diversity penalty.",
        ],
    },
    {
        "runbook_id": "rb-error-rate",
        "title": "Isolate Elevated Error Rate & Shed Load",
        "metric_keywords": (
            "error",
            "5xx",
            "429",
            "exception",
            "availability",
            "crash",
        ),
        "severity_floor": "warning",
        "estimated_mttr_seconds": 240,
        "steps": [
            "Verify liveness and readiness at /v1/diagnostics/health.",
            "Check per-tenant quota exhaustion at /v1/resilience/quotas.",
            "Rollback active canary weight to 0% until error rate drops below 1%.",
        ],
    },
    {
        "runbook_id": "rb-cache-exhaustion",
        "title": "Stabilize Semantic Cache Memory & Eviction",
        "metric_keywords": ("cache", "memory", "oom", "eviction", "ttl"),
        "severity_floor": "info",
        "estimated_mttr_seconds": 420,
        "steps": [
            "Review adaptive cache hit ratio and cluster count telemetry.",
            "Prune stale low-hit intent clusters and cap per-tenant cache slots.",
            "Re-warm top recurring tenant queries via /v1/rag/cache/warm.",
        ],
    },
]

_DEFAULT_PLAYBOOK: dict[str, Any] = {
    "runbook_id": "rb-general-escalation",
    "title": "General Incident Triage & Escalation",
    "metric_keywords": (),
    "severity_floor": "info",
    "estimated_mttr_seconds": 900,
    "steps": [
        "Acknowledge incident in timeline via /v1/rag/incidents/timeline.",
        "Collect recent OpenAPI, gateway telemetry, and postmortem summary artifacts.",
        "Escalate to on-call platform owner if SLA breach persists beyond 15 minutes.",
    ],
}


class RunbookRecommender:
    """Thread-safe recommender mapping SLA breach incidents to remediation playbooks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._total_requests = 0
        self._total_recommendations = 0
        self._breach_recommendations = 0
        self._by_runbook: dict[str, int] = {}
        self._last_recommended_at: float | None = None

    def _match_playbook(self, metric: str, severity: str) -> dict[str, Any]:
        metric_l = metric.strip().lower()
        sev_weight = _SEVERITY_WEIGHT.get(severity.strip().lower(), 1)

        best_match: dict[str, Any] | None = None
        best_score = 0
        for playbook in _PLAYBOOK_CATALOG:
            floor_weight = _SEVERITY_WEIGHT.get(playbook["severity_floor"], 1)
            if sev_weight < floor_weight:
                continue
            hits = sum(1 for kw in playbook["metric_keywords"] if kw in metric_l)
            if hits > best_score:
                best_score = hits
                best_match = playbook

        return best_match or _DEFAULT_PLAYBOOK

    def recommend(self, incidents: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(incidents, list) or not incidents:
            raise ValueError("incidents must be a non-empty list")

        recommendations: list[dict[str, Any]] = []
        breach_count = 0

        for idx, inc in enumerate(incidents):
            if not isinstance(inc, dict):
                raise TypeError(f"incident at index {idx} must be an object")

            incident_id = str(inc.get("incident_id") or f"inc-{idx + 1}")
            service = str(inc.get("service") or "rag-gateway")
            metric = str(inc.get("metric") or "unknown").strip()
            severity = str(inc.get("severity") or "warning").strip().lower()
            sla_breached = bool(inc.get("sla_breached", False))
            duration_seconds = float(inc.get("duration_seconds", 0.0) or 0.0)

            if sla_breached:
                breach_count += 1

            playbook = self._match_playbook(metric, severity)
            priority_score = _SEVERITY_WEIGHT.get(severity, 1) * 10 + (
                15 if sla_breached else 0
            )

            recommendations.append(
                {
                    "incident_id": incident_id,
                    "service": service,
                    "metric": metric,
                    "severity": severity,
                    "sla_breached": sla_breached,
                    "duration_seconds": duration_seconds,
                    "priority_score": priority_score,
                    "runbook_id": playbook["runbook_id"],
                    "title": playbook["title"],
                    "estimated_mttr_seconds": playbook["estimated_mttr_seconds"],
                    "steps": list(playbook["steps"]),
                }
            )

        recommendations.sort(key=lambda r: r["priority_score"], reverse=True)

        now = round(time.time(), 4)
        with self._lock:
            self._total_requests += 1
            self._total_recommendations += len(recommendations)
            self._breach_recommendations += breach_count
            self._last_recommended_at = now
            for rec in recommendations:
                rb_id = rec["runbook_id"]
                self._by_runbook[rb_id] = self._by_runbook.get(rb_id, 0) + 1

        return {
            "count": len(recommendations),
            "breach_count": breach_count,
            "recommendations": recommendations,
            "generated_at_epoch": now,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "catalog_size": len(_PLAYBOOK_CATALOG) + 1,
                "total_requests": self._total_requests,
                "total_recommendations": self._total_recommendations,
                "breach_recommendations": self._breach_recommendations,
                "by_runbook": dict(self._by_runbook),
                "last_recommended_at": self._last_recommended_at,
            }
