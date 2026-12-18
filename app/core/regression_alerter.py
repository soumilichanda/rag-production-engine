"""
Phase 63: Automated Regression Alerting & Gate Rollback Triggers
Consumes Phase 62 shadow-traffic replay reports to emit structured regression
alerts and trigger zero-downtime rollback hooks when parity or latency gates fail.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import RLock
from typing import Any


@dataclass
class RegressionAlert:
    alert_id: str
    severity: str
    reasons: list[str]
    avg_citation_overlap: float
    p95_regression_ratio: float
    rollback_triggered: bool
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "severity": self.severity,
            "reasons": self.reasons,
            "avg_citation_overlap": self.avg_citation_overlap,
            "p95_regression_ratio": self.p95_regression_ratio,
            "rollback_triggered": self.rollback_triggered,
            "timestamp": round(self.timestamp, 3),
        }


class RegressionAlerter:
    """Evaluates replay reports and emits cooldown-guarded regression alerts."""

    def __init__(
        self,
        min_citation_overlap: float = 0.70,
        max_p95_regression_ratio: float = 1.25,
        cooldown_sec: float = 60.0,
    ) -> None:
        self.min_citation_overlap = min_citation_overlap
        self.max_p95_regression_ratio = max_p95_regression_ratio
        self.cooldown_sec = cooldown_sec
        self._lock = RLock()
        self._total_evaluations = 0
        self._total_alerts = 0
        self._rollbacks_triggered = 0
        self._last_alert_monotonic = -1.0
        self._history: list[dict[str, Any]] = []

    def evaluate_report(
        self,
        report: dict[str, Any],
        rollback_fn: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        avg_overlap = float(report.get("avg_citation_overlap", 1.0))
        p95_ratio = float(report.get("p95_regression_ratio", 1.0))
        parity_ok = bool(
            report.get("parity_ok", avg_overlap >= self.min_citation_overlap)
        )
        latency_ok = bool(
            report.get("latency_ok", p95_ratio <= self.max_p95_regression_ratio)
        )

        reasons: list[str] = []
        if not parity_ok:
            reasons.append(
                f"citation_overlap {avg_overlap:.4f} < {self.min_citation_overlap:.4f}"
            )
        if not latency_ok:
            reasons.append(
                f"p95_regression_ratio {p95_ratio:.4f} > {self.max_p95_regression_ratio:.4f}"
            )

        if not reasons:
            severity = "ok"
        elif len(reasons) == 2 or avg_overlap < (self.min_citation_overlap - 0.15):
            severity = "critical"
        else:
            severity = "warning"

        now_mono = time.monotonic()
        rollback_triggered = False
        suppressed = False
        alert_dict: dict[str, Any] | None = None

        with self._lock:
            self._total_evaluations += 1
            if severity != "ok":
                in_cooldown = (
                    self._last_alert_monotonic >= 0.0
                    and (now_mono - self._last_alert_monotonic) < self.cooldown_sec
                )
                if in_cooldown:
                    suppressed = True
                else:
                    self._total_alerts += 1
                    self._last_alert_monotonic = now_mono
                    if severity == "critical" and rollback_fn is not None:
                        rollback_fn(report)
                        rollback_triggered = True
                        self._rollbacks_triggered += 1

                    alert = RegressionAlert(
                        alert_id=f"reg-alert-{self._total_alerts}",
                        severity=severity,
                        reasons=reasons,
                        avg_citation_overlap=round(avg_overlap, 4),
                        p95_regression_ratio=round(p95_ratio, 4),
                        rollback_triggered=rollback_triggered,
                    )
                    alert_dict = alert.to_dict()
                    self._history.append(alert_dict)
                    if len(self._history) > 50:
                        self._history = self._history[-50:]

        return {
            "severity": severity,
            "alert_emitted": alert_dict is not None,
            "suppressed_by_cooldown": suppressed,
            "rollback_triggered": rollback_triggered,
            "reasons": reasons,
            "alert": alert_dict,
        }

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_evaluations": self._total_evaluations,
                "total_alerts": self._total_alerts,
                "rollbacks_triggered": self._rollbacks_triggered,
                "min_citation_overlap": self.min_citation_overlap,
                "max_p95_regression_ratio": self.max_p95_regression_ratio,
                "cooldown_sec": self.cooldown_sec,
                "recent_alerts": list(self._history[-10:]),
            }
