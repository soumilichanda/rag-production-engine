"""Phase 68: Automated Remediation Audit Log & Policy Compliance Exporter."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from threading import RLock
from typing import Any

GENESIS_HASH = "0" * 64


class RemediationAuditLog:
    """Immutable SHA-256 hash-chained audit log for Phase 67 remediation executions."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._entries: list[dict[str, Any]] = []
        self._exports = 0

    def _compute_hash(self, entry_core: dict[str, Any]) -> str:
        payload = json.dumps(entry_core, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def record(self, execution_record: dict[str, Any]) -> dict[str, Any]:
        """Append a Phase 67 execution record to the hash-chained audit log."""
        if not isinstance(execution_record, dict):
            raise TypeError("execution_record must be a JSON object")

        execution_id = str(execution_record.get("execution_id", "")).strip()
        playbook_id = str(execution_record.get("playbook_id", "")).strip()
        service = str(execution_record.get("service", "")).strip()
        if not execution_id or not playbook_id or not service:
            raise ValueError("execution_id, playbook_id, and service are required")

        with self._lock:
            prev_hash = (
                self._entries[-1]["entry_hash"] if self._entries else GENESIS_HASH
            )
            entry_core = {
                "seq": len(self._entries) + 1,
                "execution_id": execution_id,
                "playbook_id": playbook_id,
                "service": service,
                "severity": str(execution_record.get("severity", "warning")).lower(),
                "mode": str(execution_record.get("mode", "dry_run")),
                "status": str(execution_record.get("status", "simulated")),
                "rolled_back": bool(execution_record.get("rolled_back", False)),
                "timestamp": str(
                    execution_record.get("timestamp")
                    or datetime.now(timezone.utc).isoformat()
                ),
                "prev_hash": prev_hash,
            }
            entry = {**entry_core, "entry_hash": self._compute_hash(entry_core)}
            self._entries.append(entry)
            return dict(entry)

    def verify_chain(self) -> bool:
        """Verify SHA-256 hash-chain integrity across all recorded audit entries."""
        with self._lock:
            expected_prev = GENESIS_HASH
            for entry in self._entries:
                if entry.get("prev_hash") != expected_prev:
                    return False
                entry_core = {k: v for k, v in entry.items() if k != "entry_hash"}
                if self._compute_hash(entry_core) != entry.get("entry_hash"):
                    return False
                expected_prev = entry["entry_hash"]
            return True

    def list_entries(
        self,
        *,
        service: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return filtered audit entries (most recent last) up to limit."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        with self._lock:
            filtered = self._entries
            if service:
                filtered = [e for e in filtered if e["service"] == service]
            if status:
                filtered = [e for e in filtered if e["status"] == status]
            return [dict(e) for e in filtered[-limit:]]

    def export(
        self, fmt: str = "json", *, service: str | None = None
    ) -> dict[str, Any]:
        """Export audit entries in JSON or CSV format for compliance reporting."""
        norm_fmt = fmt.strip().lower()
        if norm_fmt not in {"json", "csv"}:
            raise ValueError("format must be 'json' or 'csv'")

        entries = self.list_entries(service=service, limit=10_000)
        chain_valid = self.verify_chain()

        with self._lock:
            self._exports += 1

        if norm_fmt == "json":
            return {
                "format": "json",
                "count": len(entries),
                "chain_valid": chain_valid,
                "records": entries,
            }

        buf = io.StringIO()
        fieldnames = [
            "seq",
            "execution_id",
            "playbook_id",
            "service",
            "severity",
            "mode",
            "status",
            "rolled_back",
            "timestamp",
            "prev_hash",
            "entry_hash",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in entries:
            writer.writerow(row)
        return {
            "format": "csv",
            "count": len(entries),
            "chain_valid": chain_valid,
            "content": buf.getvalue(),
        }

    def telemetry(self) -> dict[str, Any]:
        """Return audit log integrity and export counts."""
        with self._lock:
            return {
                "total_entries": len(self._entries),
                "total_exports": self._exports,
                "chain_valid": self.verify_chain(),
                "latest_hash": self._entries[-1]["entry_hash"]
                if self._entries
                else GENESIS_HASH,
            }
