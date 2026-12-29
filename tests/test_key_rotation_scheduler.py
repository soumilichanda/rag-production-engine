import httpx
import pytest

from app.core.key_rotation_scheduler import KeyRotationScheduler
from app.main import app


def test_scheduler_policy_actions():
    scheduler = KeyRotationScheduler(
        max_age_seconds=1000.0,
        grace_window_seconds=200.0,
        auto_rotate=True,
    )

    # Fresh key -> no action
    r1 = scheduler.run_sweep("key-alpha", key_created_at=100.0, now=500.0)
    assert r1["action"] == "none"
    assert r1["new_key_id"] is None

    # Inside grace window [800, 1000) -> warning
    r2 = scheduler.run_sweep("key-alpha", key_created_at=100.0, now=950.0)
    assert r2["action"] == "warning_grace_window"

    # Past max age with auto_rotate=True -> rotated
    r3 = scheduler.run_sweep("key-alpha", key_created_at=100.0, now=1200.0)
    assert r3["action"] == "rotated"
    assert r3["new_key_id"] is not None

    # Disable auto_rotate -> expired
    scheduler.set_policy(
        max_age_seconds=1000.0, grace_window_seconds=100.0, auto_rotate=False
    )
    r4 = scheduler.run_sweep("key-alpha", key_created_at=100.0, now=1500.0)
    assert r4["action"] == "expired"

    telemetry = scheduler.get_schedule_telemetry()
    assert telemetry["total_sweeps"] == 4
    assert telemetry["action_counts"]["rotated"] == 1
    assert telemetry["action_counts"]["expired"] == 1


@pytest.mark.asyncio
async def test_phase71_key_rotation_scheduler_endpoints():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        pol_resp = await client.post(
            "/v1/rag/compliance/keys/policy",
            json={
                "max_age_seconds": 3600.0,
                "grace_window_seconds": 600.0,
                "auto_rotate": True,
            },
        )
        assert pol_resp.status_code == 200
        assert pol_resp.json()["status"] == "updated"

        sweep_resp = await client.post(
            "/v1/rag/compliance/keys/sweep",
            json={
                "active_key_id": "key-live-1",
                "key_created_at": 1000.0,
                "now": 5000.0,
            },
        )
        assert sweep_resp.status_code == 200
        assert sweep_resp.json()["sweep"]["action"] == "rotated"

        sched_resp = await client.get("/v1/rag/compliance/keys/schedule")
        assert sched_resp.status_code == 200
        assert sched_resp.json()["schedule"]["total_sweeps"] >= 1
