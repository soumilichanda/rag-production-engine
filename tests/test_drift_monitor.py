"""Async pytest suite for Phase 53: Embedding Drift Detection & Index Re-Calibration."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.drift_monitor import EmbeddingDriftMonitor
from app.main import app


def test_stable_distribution_no_drift():
    monitor = EmbeddingDriftMonitor(
        window_size=50, min_samples=5, auto_recalibrate=False
    )
    baseline_vecs = [
        [1.0, 0.05, 0.0, 0.0],
        [0.98, 0.12, 0.0, 0.0],
        [0.99, 0.08, 0.0, 0.0],
        [0.97, 0.15, 0.0, 0.0],
        [0.99, 0.04, 0.0, 0.0],
        [0.98, 0.10, 0.0, 0.0],
    ]
    monitor.fit_baseline(embeddings=baseline_vecs)
    monitor.observe(embeddings=baseline_vecs)

    report = monitor.check_drift()
    assert report.status == "STABLE"
    assert report.drift_detected is False
    assert report.centroid_cosine_shift < 0.05
    assert report.recalibrated is False


def test_critical_drift_triggers_auto_recalibration():
    monitor = EmbeddingDriftMonitor(
        window_size=50,
        min_samples=5,
        psi_critical_threshold=0.20,
        cosine_shift_threshold=0.30,
        auto_recalibrate=True,
    )
    baseline_vecs = [[1.0, 0.0, 0.0, 0.0] for _ in range(8)]
    shifted_vecs = [[0.0, 0.0, 1.0, 0.0] for _ in range(8)]

    monitor.fit_baseline(embeddings=baseline_vecs)
    monitor.observe(embeddings=shifted_vecs)

    first_report = monitor.check_drift()
    assert first_report.status == "CRITICAL_DRIFT"
    assert first_report.drift_detected is True
    assert first_report.centroid_cosine_shift >= 0.95
    assert first_report.recalibrated is True
    assert first_report.recalibration_count == 1

    # Subsequent check against the recalibrated baseline stabilizes
    second_report = monitor.check_drift()
    assert second_report.status == "STABLE"
    assert second_report.drift_detected is False


@pytest.mark.asyncio
async def test_drift_gateway_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        base_resp = await client.post(
            "/v1/rag/drift/baseline",
            json={
                "texts": [
                    "hybrid vector retrieval reciprocal rank fusion",
                    "dense semantic embeddings cosine similarity",
                    "bm25 lexical search index ranking",
                    "mmr diversity reranking context chunks",
                    "rag pipeline citation faithfulness evaluation",
                    "semantic cache warmup tenant isolation",
                ]
            },
        )
        assert base_resp.status_code == 200
        assert base_resp.json()["baseline_samples"] == 6

        drift_resp = await client.post(
            "/v1/rag/drift/check",
            json={
                "texts": [
                    "sourdough fermentation wild yeast culture hydration",
                    "caramelized onion tart pastry baking temperature",
                    "espresso extraction pressure burr grinder roast",
                    "botanical watercolor pigment granulation paper",
                    "cello suite baroque bowing articulation tempo",
                    "alpine glacier moraine sediment geology survey",
                ]
            },
        )
        assert drift_resp.status_code == 200
        body = drift_resp.json()
        assert body["drift_detected"] is True
        assert body["status"] in {"MODERATE_DRIFT", "CRITICAL_DRIFT"}

        telem_resp = await client.get("/v1/rag/drift/telemetry")
        assert telem_resp.status_code == 200
        telem = telem_resp.json()
        assert telem["status"] == "operational"
        assert telem["drift"]["total_checks"] >= 1
        assert telem["drift"]["drift_alerts"] >= 1
