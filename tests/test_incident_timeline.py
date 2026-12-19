import pytest
from httpx import ASGITransport, AsyncClient

from app.core.incident_timeline import IncidentTimelineManager
from app.main import app


def test_incident_manager_dedup_and_escalation():
    mgr = IncidentTimelineManager(escalation_threshold=2)

    first = mgr.record_alert("rag-api", "latency_p95", "warning", "p95 above 500ms")
    assert first["deduplicated"] is False
    assert first["status"] == "open"
    assert first["occurrences"] == 1

    second = mgr.record_alert("rag-api", "latency_p95", "warning", "p95 still high")
    assert second["deduplicated"] is True
    assert second["incident_id"] == first["incident_id"]
    assert second["occurrences"] == 2
    assert second["status"] == "escalated"

    resolved = mgr.resolve_incident(first["incident_id"])
    assert resolved is not None
    assert resolved["status"] == "resolved"

    third = mgr.record_alert("rag-api", "latency_p95", "warning", "regression returned")
    assert third["deduplicated"] is False
    assert third["incident_id"] != first["incident_id"]

    telemetry = mgr.telemetry()
    assert telemetry["total_recorded"] == 3
    assert telemetry["deduplicated_count"] == 1
    assert telemetry["escalated_count"] == 1
    assert telemetry["resolved_count"] == 1


@pytest.mark.anyio
async def test_incident_routes_end_to_end():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        bad = await client.post("/v1/rag/incidents/record", json={"service": ""})
        assert bad.status_code == 422

        rec = await client.post(
            "/v1/rag/incidents/record",
            json={
                "service": "retrieval-svc",
                "metric": "hit_rate",
                "severity": "critical",
                "message": "hit rate dropped below threshold",
            },
        )
        assert rec.status_code == 200
        body = rec.json()
        assert body["status"] == "escalated"
        inc_id = body["incident_id"]

        tl = await client.get("/v1/rag/incidents/timeline?status=escalated")
        assert tl.status_code == 200
        tl_body = tl.json()
        assert any(item["incident_id"] == inc_id for item in tl_body["timeline"])

        missing = await client.post("/v1/rag/incidents/inc-missing/resolve")
        assert missing.status_code == 404

        res = await client.post(f"/v1/rag/incidents/{inc_id}/resolve")
        assert res.status_code == 200
        assert res.json()["status"] == "resolved"
