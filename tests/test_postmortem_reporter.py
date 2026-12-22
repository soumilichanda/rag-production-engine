import pytest
from httpx import ASGITransport, AsyncClient

from app.core.postmortem_reporter import PostmortemReporter
from app.main import app


def test_postmortem_mttr_and_sla_breach_detection():
    reporter = PostmortemReporter(
        sla_windows_seconds={"critical": 300.0, "warning": 900.0}
    )
    report = reporter.generate_report(
        incidents=[
            {
                "incident_id": "inc-1",
                "service": "rag-api",
                "metric": "latency_p95",
                "severity": "critical",
                "status": "resolved",
                "duration_seconds": 420.0,
                "occurrences": 3,
            },
            {
                "incident_id": "inc-2",
                "service": "retrieval-svc",
                "metric": "hit_rate",
                "severity": "warning",
                "status": "resolved",
                "duration_seconds": 180.0,
                "occurrences": 1,
            },
        ],
        window_label="sprint_65",
    )
    assert report["total_incidents"] == 2
    assert report["mttr_seconds"] == 300.0
    assert report["sla_breach_count"] == 1
    assert report["sla_breaches"][0]["incident_id"] == "inc-1"
    assert report["sla_breaches"][0]["overrun_seconds"] == 120.0
    assert "# Postmortem Report" in report["markdown_summary"]


@pytest.mark.anyio
async def test_postmortem_routes_end_to_end():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        bad = await client.post("/v1/rag/postmortems/generate", json={"incidents": []})
        assert bad.status_code == 422

        gen = await client.post(
            "/v1/rag/postmortems/generate",
            json={
                "window_label": "daily_check",
                "incidents": [
                    {
                        "incident_id": "inc-99",
                        "service": "reranker",
                        "metric": "timeout_rate",
                        "severity": "critical",
                        "status": "resolved",
                        "duration_seconds": 600.0,
                    }
                ],
            },
        )
        assert gen.status_code == 200
        body = gen.json()
        assert body["status"] == "generated"
        assert body["sla_breach_count"] == 1

        tel = await client.get("/v1/rag/postmortems/telemetry")
        assert tel.status_code == 200
        tel_body = tel.json()
        assert tel_body["status"] == "operational"
        assert tel_body["postmortems"]["total_reports_generated"] >= 1
