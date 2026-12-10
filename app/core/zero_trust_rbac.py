"""
app/core/zero_trust_rbac.py
Phase 57: Hierarchical Multi-Tenant RBAC, Row-Level Document ACL Filtering &
Zero-Trust Retrieval Policy Engine.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

ROLE_HIERARCHY: dict[str, int] = {
    "viewer": 1,
    "analyst": 2,
    "engineer": 3,
    "admin": 4,
    "superadmin": 5,
}


@dataclass(frozen=True)
class AccessPrincipal:
    principal_id: str
    tenant_id: str
    role: str = "viewer"
    departments: tuple[str, ...] = ()
    clearance_level: int = 1


@dataclass(frozen=True)
class PolicyDecision:
    chunk_id: str
    allowed: bool
    reason: str
    principal_role_rank: int
    required_role_rank: int


@dataclass
class ACLFilterResult:
    principal_id: str
    tenant_id: str
    role: str
    total_candidates: int
    authorized_chunks: list[dict[str, Any]]
    denied_chunk_ids: list[str]
    decisions: list[dict[str, Any]]
    latency_ms: float = 0.0
    evaluated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ZeroTrustRetrievalPolicyEngine:
    """
    Zero-trust pre-ranking authorization engine enforcing strict tenant isolation,
    hierarchical RBAC rank inheritance, explicit principal deny-lists, and
    row-level department/classification ACLs.
    """

    def __init__(self, max_audit_entries: int = 100) -> None:
        self._lock = threading.RLock()
        self._total_evaluations = 0
        self._total_chunks_inspected = 0
        self._total_chunks_allowed = 0
        self._total_chunks_denied = 0
        self._denial_reasons: dict[str, int] = {}
        self._audit_log: deque[dict[str, Any]] = deque(maxlen=max_audit_entries)

    @staticmethod
    def _role_rank(role: str) -> int:
        return ROLE_HIERARCHY.get(role.strip().lower(), 0)

    def evaluate_chunk(
        self,
        principal: AccessPrincipal,
        chunk: dict[str, Any],
    ) -> PolicyDecision:
        chunk_id = str(chunk.get("chunk_id", "unknown"))
        meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        acl = meta.get("acl") if isinstance(meta.get("acl"), dict) else meta

        p_rank = self._role_rank(principal.role)
        min_role = str(acl.get("min_role", "viewer"))
        req_rank = self._role_rank(min_role)

        # 1. Explicit principal deny-list always overrides role rank
        denied_principals = {str(x) for x in acl.get("denied_principals", [])}
        if principal.principal_id in denied_principals:
            return PolicyDecision(
                chunk_id=chunk_id,
                allowed=False,
                reason="EXPLICIT_PRINCIPAL_DENY",
                principal_role_rank=p_rank,
                required_role_rank=req_rank,
            )

        # 2. Strict multi-tenant boundary check (unless superadmin cross-tenant override)
        doc_tenant = acl.get("tenant_id")
        allowed_tenants = {str(x) for x in acl.get("allowed_tenants", [])}
        if doc_tenant is not None:
            allowed_tenants.add(str(doc_tenant))

        if (
            allowed_tenants
            and principal.tenant_id not in allowed_tenants
            and p_rank < ROLE_HIERARCHY["superadmin"]
        ):
            return PolicyDecision(
                chunk_id=chunk_id,
                allowed=False,
                reason="TENANT_ISOLATION_VIOLATION",
                principal_role_rank=p_rank,
                required_role_rank=req_rank,
            )

        # 3. Unknown or insufficient hierarchical RBAC role
        if p_rank == 0 or p_rank < req_rank:
            return PolicyDecision(
                chunk_id=chunk_id,
                allowed=False,
                reason="INSUFFICIENT_ROLE_RANK",
                principal_role_rank=p_rank,
                required_role_rank=req_rank,
            )

        # 4. Clearance level check
        req_clearance = int(acl.get("required_clearance", 1))
        if principal.clearance_level < req_clearance:
            return PolicyDecision(
                chunk_id=chunk_id,
                allowed=False,
                reason="INSUFFICIENT_CLEARANCE_LEVEL",
                principal_role_rank=p_rank,
                required_role_rank=req_rank,
            )

        # 5. Explicit principal allow-list bypasses department restriction if matched
        allowed_principals = {str(x) for x in acl.get("allowed_principals", [])}
        if allowed_principals and principal.principal_id in allowed_principals:
            return PolicyDecision(
                chunk_id=chunk_id,
                allowed=True,
                reason="AUTHORIZED_EXPLICIT_PRINCIPAL",
                principal_role_rank=p_rank,
                required_role_rank=req_rank,
            )

        # 6. Department ACL check (admin+ holds tenant-wide departmental visibility)
        allowed_depts = {str(x).lower() for x in acl.get("allowed_departments", [])}
        if allowed_depts and p_rank < ROLE_HIERARCHY["admin"]:
            user_depts = {d.lower() for d in principal.departments}
            if not (user_depts & allowed_depts):
                return PolicyDecision(
                    chunk_id=chunk_id,
                    allowed=False,
                    reason="DEPARTMENT_ACL_MISMATCH",
                    principal_role_rank=p_rank,
                    required_role_rank=req_rank,
                )

        return PolicyDecision(
            chunk_id=chunk_id,
            allowed=True,
            reason="AUTHORIZED",
            principal_role_rank=p_rank,
            required_role_rank=req_rank,
        )

    def filter_candidates(
        self,
        principal: AccessPrincipal,
        chunks: list[dict[str, Any]],
    ) -> ACLFilterResult:
        start = time.perf_counter()
        authorized: list[dict[str, Any]] = []
        denied_ids: list[str] = []
        decisions_payload: list[dict[str, Any]] = []

        with self._lock:
            self._total_evaluations += 1
            for chunk in chunks:
                decision = self.evaluate_chunk(principal, chunk)
                self._total_chunks_inspected += 1
                decisions_payload.append(
                    {
                        "chunk_id": decision.chunk_id,
                        "allowed": decision.allowed,
                        "reason": decision.reason,
                        "principal_role_rank": decision.principal_role_rank,
                        "required_role_rank": decision.required_role_rank,
                    }
                )
                if decision.allowed:
                    self._total_chunks_allowed += 1
                    enriched = dict(chunk)
                    enriched["rbac_verified"] = True
                    enriched["rbac_reason"] = decision.reason
                    authorized.append(enriched)
                else:
                    self._total_chunks_denied += 1
                    denied_ids.append(decision.chunk_id)
                    self._denial_reasons[decision.reason] = (
                        self._denial_reasons.get(decision.reason, 0) + 1
                    )
                    self._audit_log.append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "principal_id": principal.principal_id,
                            "tenant_id": principal.tenant_id,
                            "role": principal.role,
                            "chunk_id": decision.chunk_id,
                            "reason": decision.reason,
                        }
                    )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)
        return ACLFilterResult(
            principal_id=principal.principal_id,
            tenant_id=principal.tenant_id,
            role=principal.role,
            total_candidates=len(chunks),
            authorized_chunks=authorized,
            denied_chunk_ids=denied_ids,
            decisions=decisions_payload,
            latency_ms=elapsed_ms,
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            allow_rate = (
                round(self._total_chunks_allowed / self._total_chunks_inspected, 4)
                if self._total_chunks_inspected > 0
                else 1.0
            )
            return {
                "total_evaluations": self._total_evaluations,
                "total_chunks_inspected": self._total_chunks_inspected,
                "total_chunks_allowed": self._total_chunks_allowed,
                "total_chunks_denied": self._total_chunks_denied,
                "allow_rate": allow_rate,
                "denial_reasons": dict(self._denial_reasons),
                "recent_denials": list(self._audit_log)[-10:],
            }
