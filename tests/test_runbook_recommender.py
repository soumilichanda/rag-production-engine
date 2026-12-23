import pytest
from httpx import ASGITransport, AsyncClient

from app.core.runbook_recommender import RunbookRecommender
from app.main import app


def test_runbook_matching_and_priority_ordering():
    recommender = RunbookRecommender()
    result = recommender.recommend(
        [
            {
                "incident_id": "inc-1",
                "service": "retrieval",
                "metric": "citation_overlap_drift",
                "severity": "warning",
                "sla_breached": False,
                "duration_seconds": 180,
            },
            {
                "incident_id": "inc-2",
                "service": "gateway",
                "metric": "p95_latency_ms",
                "severity": "critical",
                "sla_breached": True,
                "duration_seconds": 420,
            },
        ]
    )

    assert result["count"] == 2
    assert result["breach_count"] == 1
    assert result["recommendations"][0]["incident_id"] == "inc-2"
    assert result["recommendations"][0]["runbook_id"] == "rb-latency-p95"
    assert result["recommendations"][1]["runbook_id"] == "rb-grounding-drift"

    stats = recommender.stats()
    assert stats["total_requests"] == 1
    assert stats["total_recommendations"] == 2
    assert stats["breach_recommendations"] == 1


@pytest.mark.asyncio
async def test_runbook_gateway_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        bad_resp = await client.post("/v1/rag/runbooks/recommend", json={"incidents": []})
        assert bad_resp.status_code == 422

        ok_resp = await client.post(
            "/v1/rag/runbooks/recommend",
            json={
                "incidents": [
                    {
                        "incident_id": "inc-err",
                        "service": "gateway",
                        "metric": "http_5xx_error_rate",
                        "severity": "critical",
                        "sla_breached": True,
                        "duration_seconds": 360,
                    }
                ]
            },
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["status"] == "completed"
        assert body["recommendations"][0]["runbook_id"] == "rb-error-rate"

        tel_resp = await client.get("/v1/rag/runbooks/telemetry")
        assert tel_resp.status_code == 200
        assert tel_resp.json()["runbooks"]["total_requests"] >= 1
