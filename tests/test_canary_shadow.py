import pytest
from fastapi.testclient import TestClient

from app.core.canary_shadow import CanaryShadowTester
from app.main import app


def test_canary_shadow_ab_comparison_and_promotion():
    tester = CanaryShadowTester()
    tester.orchestrator.hybrid_orchestrator.ingest_documents(
        [
            {
                "chunk_id": "c_hnsw",
                "text": "HNSW hierarchical navigable small world graphs accelerate ANN search.",
            },
            {
                "chunk_id": "c_rrf",
                "text": "Reciprocal Rank Fusion combines dense and BM25 lexical rankings.",
            },
        ]
    )

    cfg_res = tester.configure_canary(
        shadow_config={"version": "v2.0-mmr-tuned", "top_k": 2, "mmr_lambda": 0.55},
        shadow_traffic_ratio=1.0,
    )
    assert cfg_res["status"] == "canary_configured"
    assert cfg_res["shadow_config"]["version"] == "v2.0-mmr-tuned"

    run_res = tester.evaluate_shadow_query("How does HNSW accelerate ANN search?")
    assert run_res["shadow_executed"] is True
    comp = run_res["comparison"]
    assert 0.0 <= comp["jaccard_overlap"] <= 1.0
    assert "faithfulness_delta" in comp

    promo = tester.promote_canary(min_samples=1)
    assert promo["status"] == "promoted"
    assert promo["active_config"]["version"] == "v2.0-mmr-tuned"


def test_canary_zero_downtime_rollback():
    tester = CanaryShadowTester()
    tester.configure_canary(
        shadow_config={"version": "v2.1-experimental", "top_k": 6},
        shadow_traffic_ratio=1.0,
    )
    tester.evaluate_shadow_query("test rollback query")
    tester.promote_canary(min_samples=1, force=True)
    assert tester.stats()["active_config"]["version"] == "v2.1-experimental"

    rb = tester.rollback()
    assert rb["status"] == "rolled_back"
    assert rb["active_config"]["version"] == "v1.0-prod"
    assert tester.stats()["rollbacks_total"] == 1


@pytest.mark.asyncio
async def test_gateway_canary_shadow_lifecycle():
    client = TestClient(app)

    res_cfg = client.post(
        "/v1/rag/canary/configure",
        json={
            "shadow_config": {"version": "v2.5-gateway", "top_k": 3},
            "shadow_traffic_ratio": 1.0,
        },
    )
    assert res_cfg.status_code == 200

    res_run = client.post(
        "/v1/rag/canary/shadow", json={"query": "Explain Reciprocal Rank Fusion"}
    )
    assert res_run.status_code == 200
    assert res_run.json()["shadow_executed"] is True

    res_promo = client.post(
        "/v1/rag/canary/promote", json={"min_samples": 1, "force": True}
    )
    assert res_promo.status_code == 200
    assert res_promo.json()["active_config"]["version"] == "v2.5-gateway"

    res_rb = client.post(
        "/v1/rag/canary/rollback", json={"target_version": "v1.0-prod"}
    )
    assert res_rb.status_code == 200
    assert res_rb.json()["active_config"]["version"] == "v1.0-prod"

    res_tel = client.get("/v1/rag/canary/telemetry")
    assert res_tel.status_code == 200
    assert res_tel.json()["canary"]["rollbacks_total"] >= 1
