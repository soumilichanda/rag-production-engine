"""Async pytest suite for Phase 68: Remediation Audit Log & Policy Compliance Exporter."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_remediation_audit_hash_chain_and_export():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post(
            "/v1/rag/remediation/audit/record",
            json={
                "execution_id": "rem-1001",
                "playbook_id": "pb-latency-01",
                "service": "rag-retriever",
                "severity": "critical",
                "mode": "dry_run",
                "status": "simulated",
                "rolled_back": False,
            },
        )
        assert r1.status_code == 200
        e1 = r1.json()["entry"]

        r2 = await client.post(
            "/v1/rag/remediation/audit/record",
            json={
                "execution_id": "rem-1002",
                "playbook_id": "pb-latency-01",
                "service": "rag-gateway",
                "severity": "warning",
                "mode": "live_simulated",
                "status": "executed",
                "rolled_back": False,
            },
        )
        assert r2.status_code == 200
        e2 = r2.json()["entry"]
        assert e2["prev_hash"] == e1["entry_hash"]

        # Filtered read
        list_resp = await client.get(
            "/v1/rag/remediation/audit", params={"service": "rag-gateway"}
        )
        assert list_resp.status_code == 200
        data = list_resp.json()
        assert data["chain_valid"] is True
        assert any(e["execution_id"] == "rem-1002" for e in data["entries"])

        # JSON export
        json_exp = await client.post(
            "/v1/rag/remediation/audit/export", json={"format": "json"}
        )
        assert json_exp.status_code == 200
        assert json_exp.json()["format"] == "json"
        assert json_exp.json()["chain_valid"] is True

        # CSV export
        csv_exp = await client.post(
            "/v1/rag/remediation/audit/export", json={"format": "csv"}
        )
        assert csv_exp.status_code == 200
        assert "execution_id" in csv_exp.json()["content"]
        assert "rem-1001" in csv_exp.json()["content"]


@pytest.mark.asyncio
async def test_remediation_audit_validation_errors():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        bad_rec = await client.post(
            "/v1/rag/remediation/audit/record",
            json={"execution_id": "", "playbook_id": "", "service": ""},
        )
        assert bad_rec.status_code == 422

        bad_fmt = await client.post(
            "/v1/rag/remediation/audit/export",
            json={"format": "xml"},
        )
        assert bad_fmt.status_code == 422
