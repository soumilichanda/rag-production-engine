import pytest
from httpx import ASGITransport, AsyncClient

from app.core.shadow_traffic_replayer import ShadowTrafficReplayer
from app.main import app


def test_replayer_parity_and_regression_gate():
    replayer = ShadowTrafficReplayer(
        min_citation_overlap=0.75,
        max_p95_regression_ratio=1.25,
    )
    entries = [
        {
            "request_id": "req-1",
            "query": "vector index quantization",
            "baseline_citations": ["c1", "c2"],
            "baseline_latency_ms": 10.0,
        },
        {
            "request_id": "req-2",
            "query": "semantic cache eviction",
            "baseline_citations": ["c3", "c4"],
            "baseline_latency_ms": 12.0,
        },
    ]

    # Passing candidate
    ok_report = replayer.replay(
        entries,
        candidate_fn=lambda q, t: {"citations": ["c1", "c2"] if "vector" in q else ["c3", "c4"], "latency_ms": 11.0},
    )
    assert ok_report["gate_passed"] is True
    assert ok_report["avg_citation_overlap"] == 1.0

    # Regressing candidate (low overlap + high latency)
    fail_report = replayer.replay(
        entries,
        candidate_fn=lambda q, t: {"citations": ["x9"], "latency_ms": 40.0},
    )
    assert fail_report["gate_passed"] is False
    assert fail_report["parity_ok"] is False
    assert fail_report["latency_ok"] is False

    stats = replayer.stats()
    assert stats["total_runs"] == 2
    assert stats["passed_gates"] == 1
    assert stats["regressions_detected"] == 1


@pytest.mark.asyncio
async def test_replay_gateway_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        run_resp = await client.post(
            "/v1/rag/replay/run",
            json={
                "entries": [
                    {
                        "request_id": "log-01",
                        "query": "hybrid rrf fusion",
                        "baseline_citations": ["doc-1", "doc-2"],
                        "baseline_latency_ms": 8.0,
                    }
                ]
            },
        )
        assert run_resp.status_code == 200
        body = run_resp.json()
        assert body["status"] == "completed"
        assert body["gate_passed"] is True

        tel_resp = await client.get("/v1/rag/replay/telemetry")
        assert tel_resp.status_code == 200
        assert tel_resp.json()["replay"]["total_runs"] >= 1
