import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_compliance_attest_and_verify_roundtrip():
    records = [
        {"incident_id": "inc-101", "action": "rollback", "status": "resolved"},
        {"incident_id": "inc-102", "action": "scale_up", "status": "resolved"},
    ]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        attest_resp = await client.post(
            "/v1/rag/compliance/attest",
            json={"records": records, "bundle_id": "bundle-test-01", "policy_version": "2.0"},
        )
        assert attest_resp.status_code == 200
        att = attest_resp.json()["attestation"]
        assert att["bundle_id"] == "bundle-test-01"
        assert att["record_count"] == 2

        verify_resp = await client.post(
            "/v1/rag/compliance/verify",
            json={
                "records": records,
                "bundle_id": att["bundle_id"],
                "signature_hmac_sha256": att["signature_hmac_sha256"],
                "policy_version": "2.0",
            },
        )
        assert verify_resp.status_code == 200
        assert verify_resp.json()["valid"] is True

        tampered = [{"incident_id": "inc-101", "action": "tampered", "status": "resolved"}, records[1]]
        tamper_resp = await client.post(
            "/v1/rag/compliance/verify",
            json={
                "records": tampered,
                "bundle_id": att["bundle_id"],
                "signature_hmac_sha256": att["signature_hmac_sha256"],
                "policy_version": "2.0",
            },
        )
        assert tamper_resp.status_code == 200
        assert tamper_resp.json()["valid"] is False
        assert tamper_resp.json()["status"] == "invalid"

        list_resp = await client.get("/v1/rag/compliance/attestations")
        assert list_resp.status_code == 200
        assert list_resp.json()["count"] >= 1


@pytest.mark.asyncio
async def test_compliance_validation_422():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        bad_attest = await client.post("/v1/rag/compliance/attest", json={"records": []})
        assert bad_attest.status_code == 422

        bad_verify = await client.post("/v1/rag/compliance/verify", json={"records": []})
        assert bad_verify.status_code == 422
