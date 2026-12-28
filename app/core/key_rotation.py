"""Phase 70: Key Rotation & Multi-Key Attestation Verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from typing import Any


class MultiKeyAttestationRegistry:
    """Thread-safe HMAC-SHA256 key registry with rotation, grace windows & revocation."""

    def __init__(
        self, initial_key_id: str = "key-v1", initial_secret: str | None = None
    ) -> None:
        self._lock = threading.RLock()
        self._active_key_id: str = initial_key_id
        self._keys: dict[str, dict[str, Any]] = {
            initial_key_id: {
                "secret": initial_secret or secrets.token_hex(32),
                "status": "active",
                "created_at": time.time(),
                "expires_at": None,
                "revoked_at": None,
            }
        }

    @staticmethod
    def _canonical_bytes(payload: dict[str, Any]) -> bytes:
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )

    @staticmethod
    def _compute_hmac(secret: str, payload: dict[str, Any]) -> str:
        digest = hmac.new(
            secret.encode("utf-8"),
            MultiKeyAttestationRegistry._canonical_bytes(payload),
            hashlib.sha256,
        )
        return digest.hexdigest()

    def rotate_key(
        self,
        new_key_id: str | None = None,
        grace_window_seconds: float = 3600.0,
    ) -> dict[str, Any]:
        """Rotate to a new active signing key, placing the previous key into grace period."""
        now = time.time()
        with self._lock:
            kid = new_key_id or f"key-v{len(self._keys) + 1}"
            if kid in self._keys:
                raise ValueError(f"Key ID '{kid}' already exists")

            prev_id = self._active_key_id
            prev_entry = self._keys[prev_id]
            if prev_entry["status"] == "active":
                prev_entry["status"] = "grace"
                prev_entry["expires_at"] = now + grace_window_seconds

            self._keys[kid] = {
                "secret": secrets.token_hex(32),
                "status": "active",
                "created_at": now,
                "expires_at": None,
                "revoked_at": None,
            }
            self._active_key_id = kid
            return {
                "active_key_id": kid,
                "previous_key_id": prev_id,
                "grace_window_seconds": grace_window_seconds,
                "rotated_at": now,
            }

    def revoke_key(self, key_id: str) -> dict[str, Any]:
        """Immediately revoke a non-active key so signatures made with it fail verification."""
        with self._lock:
            if key_id not in self._keys:
                raise KeyError(f"Key ID '{key_id}' not found")
            if key_id == self._active_key_id:
                raise ValueError("Cannot revoke the currently active key; rotate first")
            entry = self._keys[key_id]
            entry["status"] = "revoked"
            entry["revoked_at"] = time.time()
            return {
                "key_id": key_id,
                "status": "revoked",
                "revoked_at": entry["revoked_at"],
            }

    def sign(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Sign canonical JSON payload using the currently active key."""
        with self._lock:
            kid = self._active_key_id
            secret = self._keys[kid]["secret"]
            sig = self._compute_hmac(secret, payload)
            return {"key_id": kid, "signature": sig, "algorithm": "HMAC-SHA256"}

    def verify(
        self, payload: dict[str, Any], signature: str, key_id: str | None = None
    ) -> dict[str, Any]:
        """Verify signature against specified key or all active/unexpired-grace keys."""
        now = time.time()
        with self._lock:
            if key_id is not None:
                entry = self._keys.get(key_id)
                if entry is None:
                    return {"valid": False, "key_id": key_id, "reason": "key_not_found"}
                if entry["status"] == "revoked":
                    return {"valid": False, "key_id": key_id, "reason": "key_revoked"}
                if (
                    entry["status"] == "grace"
                    and entry["expires_at"] is not None
                    and now > entry["expires_at"]
                ):
                    return {"valid": False, "key_id": key_id, "reason": "key_expired"}
                expected = self._compute_hmac(entry["secret"], payload)
                matched = hmac.compare_digest(expected, signature)
                return {
                    "valid": matched,
                    "key_id": key_id,
                    "key_status": entry["status"],
                    "reason": "verified" if matched else "signature_mismatch",
                }

            for kid, entry in self._keys.items():
                if entry["status"] == "revoked":
                    continue
                if (
                    entry["status"] == "grace"
                    and entry["expires_at"] is not None
                    and now > entry["expires_at"]
                ):
                    continue
                expected = self._compute_hmac(entry["secret"], payload)
                if hmac.compare_digest(expected, signature):
                    return {
                        "valid": True,
                        "key_id": kid,
                        "key_status": entry["status"],
                        "reason": "verified",
                    }
            return {
                "valid": False,
                "key_id": None,
                "reason": "no_matching_active_or_grace_key",
            }

    def list_keys(self) -> list[dict[str, Any]]:
        """Return sanitized metadata for all registered keys (no secret material)."""
        with self._lock:
            return [
                {
                    "key_id": kid,
                    "status": entry["status"],
                    "is_active": kid == self._active_key_id,
                    "created_at": entry["created_at"],
                    "expires_at": entry["expires_at"],
                    "revoked_at": entry["revoked_at"],
                }
                for kid, entry in self._keys.items()
            ]
