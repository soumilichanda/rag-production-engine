import pytest
from httpx import ASGITransport, AsyncClient

from app.core.regression_alerter import RegressionAlerter
from app.main import app


def test_regression_alerter_severity_and_cooldown():
    triggered = []
    alerter = RegressionAlerter(
        min_citation_overlap=0.70,
        max_p95_regression_ratio=1.25,
        cooldown_sec=60.0,
    )

    # Healthy report -> ok, no alert
    ok_res = alerter.evaluate_report(
        {
            "avg_citation_overlap": 0.90,
            "p95_regression_ratio": 1.05,
            "parity_ok": True,
            "latency_ok": True,
        },
        rollback_fn=lambda r: triggered.append(r),
    )
    assert ok_res["severity"] == "ok"
    assert ok_res["alert_emitted"] is False
    assert ok_res["rollback_triggered"] is False
    assert len(triggered) == 0

    # Critical regression (both parity and latency fail) -> emits alert & fires rollback
    crit_res = alerter.evaluate_report(
        {
            "avg_citation_overlap": 0.40,
            "p95_regression_ratio": 1.80,
            "parity_ok": False,
            "latency_ok": False,
        },
        rollback_fn=lambda r: triggered.append(r),
    )
    assert crit_res["severity"] == "critical"
    assert crit_res["alert_emitted"] is True
    assert crit_res["rollback_triggered"] is True
    assert len(triggered) == 1

    # Immediate repeat inside cooldown window -> suppressed
    suppressed_res = alerter.evaluate_report(
        {
            "avg_citation_overlap": 0.45,
            "p95_regression_ratio": 1.75,
            "parity_ok": False,
            "latency_ok": False,
        },
        rollback_fn=lambda r: triggered.append(r),
    )
    assert suppressed_res["alert_emitted"] is False
    assert suppressed_res["suppressed_by_cooldown"] is True
    assert len(triggered) == 1

    tel = alerter.telemetry()
    assert tel["total_evaluations"] == 3
    assert tel["total_alerts"] == 1
    assert tel["rollbacks_triggered"] == 1


@pytest.mark.asyncio
async def test_regression_alert_gateway_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        eval_resp = await client.post(
            "/v1/rag/alerts/evaluate",
            json={
                "report": {
                    "avg_citation_overlap": 0.50,
                    "p95_regression_ratio": 1.60,
                    "parity_ok": False,
                    "latency_ok": False,
                },
                "auto_rollback": True,
            },
        )
        assert eval_resp.status_code == 200
        body = eval_resp.json()
        assert body["status"] == "evaluated"
        assert body["severity"] == "critical"
        assert body["alert_emitted"] is True

        tel_resp = await client.get("/v1/rag/alerts/telemetry")
        assert tel_resp.status_code == 200
        assert tel_resp.json()["alerts"]["total_alerts"] >= 1
