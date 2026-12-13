import pytest
from httpx import ASGITransport, AsyncClient

from app.core.unified_multimodal_gateway import UnifiedMultiModalGateway
from app.main import app


class _StubTableExtractor:
    def query_structured(self, query: str, tenant_id: str = "default", top_k: int = 4):
        return {
            "results": [
                {
                    "chunk_id": f"{tenant_id}:tbl_sla:row_0",
                    "text": "Tier=Enterprise | P99_Latency=12ms | Uptime=99.99%",
                }
            ]
        }


def test_gateway_v2_unit_rbac_cache_and_watermark():
    gw = UnifiedMultiModalGateway(table_extractor=_StubTableExtractor())

    denied = gw.execute(
        query="Show enterprise SLA latency",
        tenant_id="acme",
        role="viewer",
        required_role="admin",
    )
    assert denied["authorized"] is False
    assert denied["blocked"] is True
    assert "insufficient_role" in denied["denial_reason"]

    first = gw.execute(
        query="Show enterprise SLA latency",
        tenant_id="acme",
        role="admin",
        clearance="confidential",
        required_role="analyst",
    )
    assert first["authorized"] is True
    assert first["blocked"] is False
    assert first["cache_hit"] is False
    assert first["tabular_augmented"] is True
    assert "acme:tbl_sla:row_0" in first["citations"]
    assert gw.verify_watermark(
        tenant_id="acme",
        query="Show enterprise SLA latency",
        answer=first["answer"],
        citations=first["citations"],
        signature=first["watermark_signature"],
    )

    second = gw.execute(
        query="Show enterprise SLA latency",
        tenant_id="acme",
        role="admin",
        clearance="confidential",
        required_role="analyst",
    )
    assert second["cache_hit"] is True

    # Tenant isolation check: different tenant must not hit acme's cache entry
    other_tenant = gw.execute(
        query="Show enterprise SLA latency",
        tenant_id="globex",
        role="admin",
        clearance="confidential",
        required_role="analyst",
    )
    assert other_tenant["cache_hit"] is False
    assert "globex:tbl_sla:row_0" in other_tenant["citations"]


@pytest.mark.asyncio
async def test_gateway_v2_fastapi_routes_end_to_end():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        forbidden_resp = await client.post(
            "/v1/rag/v2/execute",
            json={
                "query": "Restricted architecture blueprint",
                "tenant_id": "tenant_alpha",
                "role": "viewer",
                "required_role": "engineer",
            },
        )
        assert forbidden_resp.status_code == 403

        ok_resp = await client.post(
            "/v1/rag/v2/execute",
            json={
                "query": "Production hybrid RAG architecture latency SLA",
                "tenant_id": "tenant_alpha",
                "role": "engineer",
                "clearance": "confidential",
                "use_cache": False,
            },
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["authorized"] is True
        assert body["gateway_version"] == "v2"
        assert len(body["watermark_signature"]) == 64

        verify_resp = await client.post(
            "/v1/rag/v2/verify-watermark",
            json={
                "tenant_id": "tenant_alpha",
                "query": "Production hybrid RAG architecture latency SLA",
                "answer": body["answer"],
                "citations": body["citations"],
                "watermark_signature": body["watermark_signature"],
            },
        )
        assert verify_resp.status_code == 200
        assert verify_resp.json()["valid"] is True

        obs_resp = await client.get("/v1/rag/v2/observability")
        assert obs_resp.status_code == 200
        obs = obs_resp.json()
        assert obs["status"] == "operational"
        assert obs["traffic"]["total_requests"] >= 2
