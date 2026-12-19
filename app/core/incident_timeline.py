"""
Phase 64: Alert Deduplication, Escalation Policies & Incident Timeline
Consumes Phase 63 RegressionAlerter outputs, deduplicates active incidents,
applies escalation thresholds, and records a structured incident timeline.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field


@dataclass
class IncidentEvent:
    incident_id: str
    service: str
    metric: str
    severity: str
    message: str
    status: str = "open"  # open | escalated | resolved
    occurrences: int = 1
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    resolved_at: float | None = None


class IncidentTimelineManager:
    def __init__(self, escalation_threshold: int = 2) -> None:
        self.escalation_threshold = escalation_threshold
        self._lock = threading.RLock()
        self._incidents: dict[str, IncidentEvent] = {}
        self._active_by_key: dict[str, str] = {}
        self._total_recorded = 0
        self._deduplicated_count = 0
        self._escalated_count = 0
        self._resolved_count = 0

    def _fingerprint(self, service: str, metric: str) -> str:
        return f"{service.strip().lower()}::{metric.strip().lower()}"

    def record_alert(
        self,
        service: str,
        metric: str,
        severity: str,
        message: str,
    ) -> dict:
        now = time.time()
        norm_severity = severity.strip().lower()
        key = self._fingerprint(service, metric)

        with self._lock:
            self._total_recorded += 1
            active_id = self._active_by_key.get(key)

            if active_id and active_id in self._incidents:
                inc = self._incidents[active_id]
                inc.occurrences += 1
                inc.updated_at = now
                inc.message = message
                if norm_severity == "critical" or inc.severity == "ok":
                    inc.severity = norm_severity
                self._deduplicated_count += 1
                deduplicated = True

                if inc.status == "open" and (
                    norm_severity == "critical"
                    or inc.occurrences >= self.escalation_threshold
                ):
                    inc.status = "escalated"
                    self._escalated_count += 1
            else:
                incident_id = f"inc-{uuid.uuid4().hex[:8]}"
                status = "escalated" if norm_severity == "critical" else "open"
                if status == "escalated":
                    self._escalated_count += 1

                inc = IncidentEvent(
                    incident_id=incident_id,
                    service=service,
                    metric=metric,
                    severity=norm_severity,
                    message=message,
                    status=status,
                    occurrences=1,
                    created_at=now,
                    updated_at=now,
                )
                self._incidents[incident_id] = inc
                self._active_by_key[key] = incident_id
                deduplicated = False

            return {
                "incident_id": inc.incident_id,
                "service": inc.service,
                "metric": inc.metric,
                "severity": inc.severity,
                "status": inc.status,
                "occurrences": inc.occurrences,
                "deduplicated": deduplicated,
                "message": inc.message,
                "updated_at": inc.updated_at,
            }

    def resolve_incident(self, incident_id: str) -> dict | None:
        now = time.time()
        with self._lock:
            inc = self._incidents.get(incident_id)
            if not inc:
                return None

            if inc.status != "resolved":
                inc.status = "resolved"
                inc.resolved_at = now
                inc.updated_at = now
                self._resolved_count += 1
                key = self._fingerprint(inc.service, inc.metric)
                if self._active_by_key.get(key) == incident_id:
                    del self._active_by_key[key]

            return {
                "incident_id": inc.incident_id,
                "status": inc.status,
                "resolved_at": inc.resolved_at,
            }

    def get_timeline(self, status: str | None = None) -> list[dict]:
        with self._lock:
            items = list(self._incidents.values())
            if status:
                target = status.strip().lower()
                items = [i for i in items if i.status == target]
            items.sort(key=lambda i: i.updated_at, reverse=True)
            return [
                {
                    "incident_id": i.incident_id,
                    "service": i.service,
                    "metric": i.metric,
                    "severity": i.severity,
                    "status": i.status,
                    "occurrences": i.occurrences,
                    "message": i.message,
                    "created_at": i.created_at,
                    "updated_at": i.updated_at,
                    "resolved_at": i.resolved_at,
                }
                for i in items
            ]

    def telemetry(self) -> dict:
        with self._lock:
            return {
                "total_recorded": self._total_recorded,
                "active_incidents": len(self._active_by_key),
                "deduplicated_count": self._deduplicated_count,
                "escalated_count": self._escalated_count,
                "resolved_count": self._resolved_count,
                "escalation_threshold": self.escalation_threshold,
            }
