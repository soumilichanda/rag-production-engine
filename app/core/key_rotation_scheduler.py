"""
Phase 71: Compliance Key Expiration Policies & Automated Rotation Scheduler
Tracks key age policies, grace-window expirations, and automated rotation sweeps.
"""

import time
import uuid
from dataclasses import asdict, dataclass
from threading import RLock
from typing import Any


@dataclass
class KeyRotationPolicy:
    policy_id: str
    max_age_seconds: float
    grace_window_seconds: float
    auto_rotate: bool = True
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScheduledSweepRecord:
    sweep_id: str
    checked_at: float
    key_id: str
    key_age_seconds: float
    action: str  # "none", "warning_grace_window", "rotated", "expired"
    new_key_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KeyRotationScheduler:
    """Thread-safe policy evaluator and automated rotation sweep scheduler."""

    def __init__(
        self,
        max_age_seconds: float = 86400.0 * 30,
        grace_window_seconds: float = 86400.0 * 3,
        auto_rotate: bool = True,
    ) -> None:
        self._lock = RLock()
        self._policy = KeyRotationPolicy(
            policy_id=f"pol-{uuid.uuid4().hex[:8]}",
            max_age_seconds=max_age_seconds,
            grace_window_seconds=grace_window_seconds,
            auto_rotate=auto_rotate,
            updated_at=time.time(),
        )
        self._sweeps: list[ScheduledSweepRecord] = []

    def set_policy(
        self,
        max_age_seconds: float,
        grace_window_seconds: float = 3600.0,
        auto_rotate: bool = True,
    ) -> dict[str, Any]:
        if max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be > 0")
        if grace_window_seconds < 0:
            raise ValueError("grace_window_seconds must be >= 0")

        with self._lock:
            self._policy = KeyRotationPolicy(
                policy_id=f"pol-{uuid.uuid4().hex[:8]}",
                max_age_seconds=max_age_seconds,
                grace_window_seconds=grace_window_seconds,
                auto_rotate=auto_rotate,
                updated_at=time.time(),
            )
            return self._policy.to_dict()

    def get_policy(self) -> dict[str, Any]:
        with self._lock:
            return self._policy.to_dict()

    def run_sweep(
        self,
        active_key_id: str,
        key_created_at: float,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not active_key_id:
            raise ValueError("active_key_id is required")

        current_ts = time.time() if now is None else now
        age = max(0.0, current_ts - key_created_at)

        with self._lock:
            pol = self._policy
            grace_start = max(0.0, pol.max_age_seconds - pol.grace_window_seconds)
            new_key_id: str | None = None

            if age >= pol.max_age_seconds:
                if pol.auto_rotate:
                    action = "rotated"
                    new_key_id = f"key-{uuid.uuid4().hex[:12]}"
                else:
                    action = "expired"
            elif age >= grace_start:
                action = "warning_grace_window"
            else:
                action = "none"

            record = ScheduledSweepRecord(
                sweep_id=f"swp-{uuid.uuid4().hex[:10]}",
                checked_at=current_ts,
                key_id=active_key_id,
                key_age_seconds=round(age, 3),
                action=action,
                new_key_id=new_key_id,
            )
            self._sweeps.append(record)
            return record.to_dict()

    def get_schedule_telemetry(self, limit: int = 25) -> dict[str, Any]:
        with self._lock:
            recent = [s.to_dict() for s in self._sweeps[-max(limit, 1) :]]
            counts = {
                "none": sum(1 for s in self._sweeps if s.action == "none"),
                "warning_grace_window": sum(
                    1 for s in self._sweeps if s.action == "warning_grace_window"
                ),
                "rotated": sum(1 for s in self._sweeps if s.action == "rotated"),
                "expired": sum(1 for s in self._sweeps if s.action == "expired"),
            }
            return {
                "policy": self._policy.to_dict(),
                "total_sweeps": len(self._sweeps),
                "action_counts": counts,
                "recent_sweeps": recent,
            }
