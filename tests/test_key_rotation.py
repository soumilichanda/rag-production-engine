"""Async pytest suite for Phase 70: Key Rotation & Multi-Key Attestation Verification."""

import httpx
import pytest

from app.core.key_rotation import MultiKeyAttestationRegistry
from app.main import app


def test_key_rotation_grace_window_and_revocation():
    reg = MultiKeyAttestationRegistry(initial_key_id="k1")
    payload = {"bundle_id": "b-001", "status": "compliant"}

    sig_k1 = reg.sign(payload)
    assert sig_k1["key_id"] == "k1"

    rot = reg.rotate_key(new_key_id="k2", grace_window_seconds=300.0)
    assert rot["active_key_id"] == "k2"
    assert rot["previous_key_id"] == "k1"

    # Old key remains valid during grace period
    assert reg.verify(payload, sig_k1["signature"])["valid"] is True
    assert (
        reg.verify(payload, sig_k1["signature"], key_id="k1")["key_status"] == "grace"
    )

    # New key signs and verifies cleanly
    sig_k2 = reg.sign(payload)
    assert sig_k2["key_id"] == "k2"
    assert reg.verify(payload, sig_k2["signature"])["valid"] is True

    # Revoking old key invalidates its signatures immediately
    reg.revoke_key("k1")
    assert reg.verify(payload, sig_k1["signature"])["valid"] is False
    assert (
        reg.verify(payload, sig_k1["signature"], key_id="k1")["reason"] == "key_revoked"
    )


@pytest.mark.anyio
async def test_phase70_gateway_routes():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res_keys = await client.get("/v1/rag/compliance/keys")
        assert res_keys.status_code == 200
        assert res_keys.json()["count"] >= 1

        res_rot = await client.post(
            "/v1/rag/compliance/keys/rotate",
            json={"new_key_id": "phase70-rot-test", "grace_window_seconds": 60.0},
        )
        assert res_rot.status_code == 200
        assert res_rot.json()["active_key_id"] == "phase70-rot-test"

        res_bad = await client.post("/v1/rag/compliance/verify-rotated", json={})
        assert res_bad.status_code == 422
