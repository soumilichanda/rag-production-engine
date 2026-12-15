import pytest
from httpx import ASGITransport, AsyncClient

from app.core.canary_rollout_controller import CanaryRolloutController
from app.main import app


def test_canary_progressive_promotion_on_healthy_shadow():
    ctrl = CanaryRolloutController(
        v1_executor=lambda q, t, k: {"answer": f"A:{q}", "citations": ["doc1", "doc2"]},
        v2_executor=lambda q, t, k: {"answer": f"A:{q}", "citations": ["doc1", "doc2"]},
        initial_weight_pct=10,
        min_samples_for_gate=2,
        min_citation_overlap=0.80,
    )
    ctrl.mirror_query("What is HNSW?", tenant_id="acme")
    ctrl.mirror_query("How does RRF fusion work?", tenant_id="acme")

    gate = ctrl.evaluate_rollout(auto_adjust=True)
    assert gate["action"] == "PROMOTE"
    assert gate["previous_weight_pct"] == 10
    assert gate["canary_weight_pct"] == 25
    assert ctrl.telemetry()["promotions_total"] == 1


def test_canary_auto_rollback_on_citation_divergence():
    ctrl = CanaryRolloutController(
        v1_executor=lambda q, t, k: {"answer": "grounded", "citations": ["c1", "c2"]},
        v2_executor=lambda q, t, k: {"answer": "drifted", "citations": ["c9"]},
        initial_weight_pct=25,
        min_samples_for_gate=2,
        min_citation_overlap=0.75,
    )
    ctrl.mirror_query("query 1")
    ctrl.mirror_query("query 2")

    gate = ctrl.evaluate_rollout(auto_adjust=True)
    assert gate["action"] == "ROLLBACK"
    assert gate["canary_weight_pct"] == 0
    assert gate["state"] == "ROLLED_BACK"
    assert ctrl.telemetry()["rollbacks_total"] == 1


@pytest.mark.asyncio
async def test_phase61_canary_gateway_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        reset_res = await client.post(
            "/v1/rag/v2/canary/reset", json={"weight_pct": 10}
        )
        assert reset_res.status_code == 200

        s1 = await client.post(
            "/v1/rag/v2/canary/shadow",
            json={
                "query": "Explain hybrid semantic retrieval",
                "tenant_id": "tenant-alpha",
            },
        )
        assert s1.status_code == 200
        assert s1.json()["shadow_mirrored"] is True

        s2 = await client.post(
            "/v1/rag/v2/canary/shadow",
            json={
                "query": "Describe zero-trust RBAC clearance",
                "tenant_id": "tenant-alpha",
            },
        )
        assert s2.status_code == 200

        eval_res = await client.post(
            "/v1/rag/v2/canary/evaluate", json={"auto_adjust": True}
        )
        assert eval_res.status_code == 200
        assert eval_res.json()["action"] in {"PROMOTE", "ROLLBACK", "STEADY"}

        tel_res = await client.get("/v1/rag/v2/canary/telemetry")
        assert tel_res.status_code == 200
        assert tel_res.json()["canary_rollout"]["shadowed_requests"] >= 2
