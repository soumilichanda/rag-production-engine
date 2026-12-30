"""Async pytest suite for Phase 72: Compliance Key Alert Dispatcher & Webhook Notifications."""

import httpx
import pytest

from app.core.key_alert_dispatcher import KeyAlertDispatcher
from app.main import app


def test_webhook_registration_dispatch_and_deduplication():
    dispatcher = KeyAlertDispatcher(cooldown_seconds=60.0)
    wh = dispatcher.register_webhook(
        url="https://hooks.example.com/compliance",
        events=["grace_window", "expired"],
        webhook_id="wh-sec",
    )
    assert wh["webhook_id"] == "wh-sec"

    # First grace_window alert delivers
    first = dispatcher.dispatch_alert(
        key_id="k-01",
        event_type="grace_window",
        severity="warning",
        now=1000.0,
    )
    assert first["delivered_count"] == 1
    assert first["suppressed_count"] == 0

    # Repeated alert inside cooldown window is deduplicated
    second = dispatcher.dispatch_alert(
        key_id="k-01",
        event_type="grace_window",
        severity="warning",
        now=1020.0,
    )
    assert second["delivered_count"] == 0
    assert second["suppressed_count"] == 1

    # After cooldown expires, alert delivers again
    third = dispatcher.dispatch_alert(
        key_id="k-01",
        event_type="grace_window",
        severity="warning",
        now=1065.0,
    )
    assert third["delivered_count"] == 1

    stats = dispatcher.telemetry()
    assert stats["total_dispatched"] == 2
    assert stats["total_deduplicated"] == 1


@pytest.mark.anyio
async def test_phase72_gateway_routes():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res_bad = await client.post(
            "/v1/rag/compliance/alerts/register",
            json={"url": "invalid-url"},
        )
        assert res_bad.status_code == 422

        res_reg = await client.post(
            "/v1/rag/compliance/alerts/register",
            json={
                "url": "https://hooks.example.com/keys",
                "events": ["rotated", "expired"],
            },
        )
        assert res_reg.status_code == 200
        assert res_reg.json()["status"] == "registered"

        res_disp = await client.post(
            "/v1/rag/compliance/alerts/dispatch",
            json={"key_id": "key-p72", "event_type": "rotated", "severity": "info"},
        )
        assert res_disp.status_code == 200
        assert res_disp.json()["delivered_count"] >= 1

        res_tel = await client.get("/v1/rag/compliance/alerts/telemetry")
        assert res_tel.status_code == 200
        assert res_tel.json()["alerts"]["total_dispatched"] >= 1
