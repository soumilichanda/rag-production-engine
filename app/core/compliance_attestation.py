"""
Phase 69: Signed Compliance Attestation & Bundle Verification
Signs remediation audit bundles with HMAC-SHA256 and verifies bundle integrity
using constant-time signature comparison.
"""

import hashlib
import hmac
import json
import time
import uuid
from dataclasses import asdict, dataclass
from threading import RLock
from typing import Any


@dataclass(frozen=True)
class AttestationRecord:
    attestation_id: str
    bundle_id: str
    issuer: str
    policy_version: str
    payload_sha256: str
    signature_hmac_sha256: str
    record_count: int
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ComplianceAttestationService:
    """Thread-safe HMAC-SHA256 compliance bundle signer and verifier."""

    def __init__(
        self, signing_secret: str = "rag-engine-phase69-default-secret"
    ) -> None:
        if not signing_secret or not isinstance(signing_secret, str):
            raise TypeError("signing_secret must be a non-empty string")
        self._secret = signing_secret.encode("utf-8")
        self._lock = RLock()
        self._attestations: list[AttestationRecord] = []

    @staticmethod
    def _canonical_json(payload: Any) -> bytes:
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")

    def _compute_digest(self, records: list[dict[str, Any]]) -> str:
        return hashlib.sha256(self._canonical_json(records)).hexdigest()

    def _sign_digest(
        self,
        bundle_id: str,
        issuer: str,
        policy_version: str,
        payload_sha256: str,
    ) -> str:
        message = f"{bundle_id}|{issuer}|{policy_version}|{payload_sha256}".encode()
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    def attest_bundle(
        self,
        records: list[dict[str, Any]],
        bundle_id: str | None = None,
        issuer: str = "rag-production-engine",
        policy_version: str = "1.0",
    ) -> dict[str, Any]:
        if not isinstance(records, list):
            raise TypeError("records must be a list of audit entry dicts")
        if not records:
            raise ValueError("records must be non-empty")

        resolved_bundle_id = bundle_id or f"bundle-{uuid.uuid4().hex[:12]}"
        payload_sha256 = self._compute_digest(records)
        signature = self._sign_digest(
            resolved_bundle_id, issuer, policy_version, payload_sha256
        )

        record = AttestationRecord(
            attestation_id=f"att-{uuid.uuid4().hex[:12]}",
            bundle_id=resolved_bundle_id,
            issuer=issuer,
            policy_version=policy_version,
            payload_sha256=payload_sha256,
            signature_hmac_sha256=signature,
            record_count=len(records),
            created_at=time.time(),
        )
        with self._lock:
            self._attestations.append(record)
        return record.to_dict()

    def verify_bundle(
        self,
        records: list[dict[str, Any]],
        bundle_id: str,
        signature_hmac_sha256: str,
        issuer: str = "rag-production-engine",
        policy_version: str = "1.0",
    ) -> dict[str, Any]:
        if not isinstance(records, list):
            raise TypeError("records must be a list of audit entry dicts")
        if not bundle_id or not signature_hmac_sha256:
            raise ValueError("bundle_id and signature_hmac_sha256 are required")

        actual_digest = self._compute_digest(records)
        expected_signature = self._sign_digest(
            bundle_id, issuer, policy_version, actual_digest
        )
        valid = hmac.compare_digest(expected_signature, signature_hmac_sha256)

        return {
            "bundle_id": bundle_id,
            "valid": valid,
            "payload_sha256": actual_digest,
            "record_count": len(records),
        }

    def list_attestations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = self._attestations[-max(limit, 1) :]
            return [item.to_dict() for item in items]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total = len(self._attestations)
            total_records = sum(item.record_count for item in self._attestations)
            return {
                "total_attestations": total,
                "total_attested_records": total_records,
            }
