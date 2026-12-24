"""Phase 67: Remediation Execution Simulator & Approval Gate."""

from __future__ import annotations

from datetime import datetime, timezone
from threading import RLock
from typing import Any
from uuid import uuid4


class RemediationExecutor:
    """Executes Phase 66 remediation playbooks with dry-run & approval gating."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._total_requests = 0
        self._executed = 0
        self._dry_runs = 0
        self._awaiting_approval = 0
        self._rolled_back = 0
        self._history: list[dict[str, Any]] = []

    def execute(
        self,
        playbook: dict[str, Any],
        *,
        dry_run: bool = True,
        approved: bool = False,
        simulate_failure: bool = False,
    ) -> dict[str, Any]:
        """Simulate or gate execution of a recommended remediation playbook."""
        if not isinstance(playbook, dict):
            raise TypeError("playbook must be a JSON object")

        playbook_id = str(playbook.get("playbook_id", "")).strip()
        service = str(playbook.get("service", "")).strip()
        severity = str(playbook.get("severity", "warning")).strip().lower()
        steps = playbook.get("steps", [])

        if not playbook_id or not service:
            raise ValueError("playbook_id and service are required")
        if severity not in {"ok", "warning", "critical"}:
            raise ValueError("severity must be one of: ok, warning, critical")
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps must be a non-empty list")

        requires_approval = bool(
            playbook.get("requires_approval", severity == "critical")
        )
        execution_id = f"rem-{uuid4().hex[:8]}"
        timestamp = datetime.now(timezone.utc).isoformat()

        with self._lock:
            self._total_requests += 1

            if requires_approval and not approved and not dry_run:
                self._awaiting_approval += 1
                record = {
                    "execution_id": execution_id,
                    "playbook_id": playbook_id,
                    "service": service,
                    "severity": severity,
                    "mode": "gated",
                    "status": "awaiting_approval",
                    "steps_executed": [],
                    "rolled_back": False,
                    "timestamp": timestamp,
                }
                self._history.append(record)
                return record

            if dry_run:
                self._dry_runs += 1
                record = {
                    "execution_id": execution_id,
                    "playbook_id": playbook_id,
                    "service": service,
                    "severity": severity,
                    "mode": "dry_run",
                    "status": "simulated",
                    "steps_executed": [str(step) for step in steps],
                    "rolled_back": False,
                    "timestamp": timestamp,
                }
                self._history.append(record)
                return record

            if simulate_failure:
                self._rolled_back += 1
                record = {
                    "execution_id": execution_id,
                    "playbook_id": playbook_id,
                    "service": service,
                    "severity": severity,
                    "mode": "live_simulated",
                    "status": "rolled_back",
                    "steps_executed": [str(steps[0])],
                    "rolled_back": True,
                    "timestamp": timestamp,
                }
                self._history.append(record)
                return record

            self._executed += 1
            record = {
                "execution_id": execution_id,
                "playbook_id": playbook_id,
                "service": service,
                "severity": severity,
                "mode": "live_simulated",
                "status": "executed",
                "steps_executed": [str(step) for step in steps],
                "rolled_back": False,
                "timestamp": timestamp,
            }
            self._history.append(record)
            return record

    def telemetry(self) -> dict[str, Any]:
        """Return thread-safe execution gate telemetry."""
        with self._lock:
            return {
                "total_requests": self._total_requests,
                "executed": self._executed,
                "dry_runs": self._dry_runs,
                "awaiting_approval": self._awaiting_approval,
                "rolled_back": self._rolled_back,
                "recent_executions": list(self._history[-5:]),
            }
