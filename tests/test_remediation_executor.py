"""Async pytest suite for Phase 67: Remediation Execution Simulator & Approval Gate."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_remediation_dry_run_and_approval_gate():
    playbook = {
        "playbook_id": "pb-latency-01",
        "service": "rag-retriever",
        "severity": "critical",
        "steps": ["scale_replicas", "flush_stale_cache"],
        "requires_approval": True,
    }

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Dry-run simulates without requiring approval
        dry_resp = await client.post(
            "/v1/rag/remediation/execute",
            json={"playbook": playbook, "dry_run": True},
        )
        assert dry_resp.status_code == 200
        dry_data = dry_resp.json()
        assert dry_data["mode"] == "dry_run"
        assert dry_data["status"] == "simulated"
        assert len(dry_data["steps_executed"]) == 2

        # 2. Live execution without approval is gated
        gated_resp = await client.post(
            "/v1/rag/remediation/execute",
            json={"playbook": playbook, "dry_run": False, "approved": False},
        )
        assert gated_resp.status_code == 200
        gated_data = gated_resp.json()
        assert gated_data["mode"] == "gated"
        assert gated_data["status"] == "awaiting_approval"
        assert gated_data["steps_executed"] == []

        # 3. Approved failure triggers rollback
        rb_resp = await client.post(
            "/v1/rag/remediation/execute",
            json={
                "playbook": playbook,
                "dry_run": False,
                "approved": True,
                "simulate_failure": True,
            },
        )
        assert rb_resp.status_code == 200
        rb_data = rb_resp.json()
        assert rb_data["status"] == "rolled_back"
        assert rb_data["rolled_back"] is True

        # 4. Approved live execution succeeds
        exec_resp = await client.post(
            "/v1/rag/remediation/execute",
            json={"playbook": playbook, "dry_run": False, "approved": True},
        )
        assert exec_resp.status_code == 200
        assert exec_resp.json()["status"] == "executed"

        # 5. Telemetry reflects all counts
        tel_resp = await client.get("/v1/rag/remediation/telemetry")
        assert tel_resp.status_code == 200
        stats = tel_resp.json()["remediation"]
        assert stats["total_requests"] >= 4
        assert stats["executed"] >= 1
        assert stats["dry_runs"] >= 1
        assert stats["awaiting_approval"] >= 1
        assert stats["rolled_back"] >= 1


@pytest.mark.asyncio
async def test_remediation_validation_errors():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/rag/remediation/execute",
            json={"playbook": "not-an-object"},
        )
        assert resp.status_code == 422

        bad_resp = await client.post(
            "/v1/rag/remediation/execute",
            json={"playbook": {"playbook_id": "", "service": "", "steps": []}},
        )
        assert bad_resp.status_code == 422
