"""
Phase 65: Automated Postmortem Generator & SLA Breach Reporting
Consumes Phase 64 incident timelines to compute MTTR, detect SLA breaches,
and emit structured postmortem reports with remediation action items.
"""

import time
from threading import RLock
from typing import Any


class PostmortemReporter:
    """Thread-safe postmortem report generator and SLA breach tracker."""

    def __init__(
        self,
        sla_windows_seconds: dict[str, float] | None = None,
    ) -> None:
        self.sla_windows_seconds: dict[str, float] = sla_windows_seconds or {
            "critical": 300.0,
            "warning": 900.0,
            "info": 1800.0,
        }
        self._lock = RLock()
        self._reports: list[dict[str, Any]] = []
        self._total_generated = 0
        self._total_breaches = 0

    def generate_report(
        self,
        incidents: list[dict[str, Any]],
        window_label: str = "last_24h",
    ) -> dict[str, Any]:
        if not incidents:
            raise ValueError("incidents must be a non-empty list")

        resolved_durations: list[float] = []
        breaches: list[dict[str, Any]] = []
        by_service: dict[str, int] = {}

        for item in incidents:
            service = str(item.get("service", "unknown")).strip() or "unknown"
            metric = str(item.get("metric", "unknown")).strip() or "unknown"
            severity = str(item.get("severity", "warning")).strip().lower()
            inc_id = str(item.get("incident_id", "inc-unknown"))
            occurrences = int(item.get("occurrences", 1))
            duration_s = float(item.get("duration_seconds", 0.0))
            status = str(item.get("status", "open")).strip().lower()

            by_service[service] = by_service.get(service, 0) + 1
            if status == "resolved" or duration_s > 0.0:
                resolved_durations.append(duration_s)

            sla_limit = self.sla_windows_seconds.get(severity, 900.0)
            if duration_s > sla_limit:
                breaches.append(
                    {
                        "incident_id": inc_id,
                        "service": service,
                        "metric": metric,
                        "severity": severity,
                        "duration_seconds": round(duration_s, 2),
                        "sla_limit_seconds": sla_limit,
                        "overrun_seconds": round(duration_s - sla_limit, 2),
                        "occurrences": occurrences,
                    }
                )

        mttr_seconds = (
            round(sum(resolved_durations) / len(resolved_durations), 2)
            if resolved_durations
            else 0.0
        )

        action_items = [
            f"Add automated regression guard for {b['service']}::{b['metric']} "
            f"(exceeded {b['sla_limit_seconds']}s SLA by {b['overrun_seconds']}s)."
            for b in breaches
        ]
        if not action_items:
            action_items.append(
                "All incidents stayed within SLA windows; maintain current escalation thresholds."
            )

        report_id = f"pm-{int(time.time() * 1000)}"
        markdown_lines = [
            f"# Postmortem Report ({report_id})",
            f"- **Window:** {window_label}",
            f"- **Total Incidents:** {len(incidents)}",
            f"- **MTTR (s):** {mttr_seconds}",
            f"- **SLA Breaches:** {len(breaches)}",
            "",
            "## Action Items",
            *[f"- {item}" for item in action_items],
        ]

        report: dict[str, Any] = {
            "report_id": report_id,
            "window_label": window_label,
            "total_incidents": len(incidents),
            "resolved_count": len(resolved_durations),
            "mttr_seconds": mttr_seconds,
            "sla_breach_count": len(breaches),
            "sla_breaches": breaches,
            "incidents_by_service": by_service,
            "action_items": action_items,
            "markdown_summary": "\n".join(markdown_lines),
        }

        with self._lock:
            self._total_generated += 1
            self._total_breaches += len(breaches)
            self._reports.append(
                {
                    "report_id": report_id,
                    "window_label": window_label,
                    "total_incidents": len(incidents),
                    "mttr_seconds": mttr_seconds,
                    "sla_breach_count": len(breaches),
                }
            )

        return report

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_reports_generated": self._total_generated,
                "total_sla_breaches_flagged": self._total_breaches,
                "sla_windows_seconds": dict(self.sla_windows_seconds),
                "recent_reports": list(self._reports[-10:]),
            }
