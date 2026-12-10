import httpx
import pytest

from app.core.zero_trust_rbac import AccessPrincipal, ZeroTrustRetrievalPolicyEngine
from app.main import app


def test_tenant_isolation_and_role_hierarchy():
    engine = ZeroTrustRetrievalPolicyEngine()
    chunks = [
        {
            "chunk_id": "c_public_viewer",
            "text": "General engineering handbook",
            "metadata": {"tenant_id": "tenant-a", "min_role": "viewer"},
        },
        {
            "chunk_id": "c_eng_only",
            "text": "Production database failover runbook",
            "metadata": {
                "tenant_id": "tenant-a",
                "min_role": "engineer",
                "allowed_departments": ["platform"],
            },
        },
        {
            "chunk_id": "c_tenant_b",
            "text": "Tenant B confidential M&A roadmap",
            "metadata": {"tenant_id": "tenant-b", "min_role": "viewer"},
        },
    ]

    viewer_a = AccessPrincipal(
        principal_id="u1",
        tenant_id="tenant-a",
        role="viewer",
        departments=("platform",),
    )
    res_viewer = engine.filter_candidates(viewer_a, chunks)
    assert [c["chunk_id"] for c in res_viewer.authorized_chunks] == ["c_public_viewer"]
    assert set(res_viewer.denied_chunk_ids) == {"c_eng_only", "c_tenant_b"}

    eng_a = AccessPrincipal(
        principal_id="u2",
        tenant_id="tenant-a",
        role="engineer",
        departments=("platform",),
    )
    res_eng = engine.filter_candidates(eng_a, chunks)
    assert [c["chunk_id"] for c in res_eng.authorized_chunks] == [
        "c_public_viewer",
        "c_eng_only",
    ]
    assert res_eng.denied_chunk_ids == ["c_tenant_b"]


def test_explicit_deny_and_department_acl():
    engine = ZeroTrustRetrievalPolicyEngine()
    chunks = [
        {
            "chunk_id": "c_finance_audit",
            "text": "Q4 payroll and ledger audit",
            "metadata": {
                "tenant_id": "acme",
                "min_role": "analyst",
                "allowed_departments": ["finance"],
                "denied_principals": ["u_suspended"],
            },
        }
    ]

    suspended = AccessPrincipal(
        principal_id="u_suspended",
        tenant_id="acme",
        role="admin",
        departments=("finance",),
    )
    assert engine.filter_candidates(suspended, chunks).authorized_chunks == []

    ops_analyst = AccessPrincipal(
        principal_id="u_ops",
        tenant_id="acme",
        role="analyst",
        departments=("operations",),
    )
    res_ops = engine.filter_candidates(ops_analyst, chunks)
    assert res_ops.authorized_chunks == []
    assert res_ops.decisions[0]["reason"] == "DEPARTMENT_ACL_MISMATCH"


@pytest.mark.asyncio
async def test_zero_trust_rbac_gateway_endpoints():
    transport = httpx.ASGITransport(app=app)
    corpus = [
        {
            "chunk_id": "doc_1",
            "text": "Zero trust vector search architecture",
            "metadata": {"tenant_id": "org-1", "min_role": "analyst"},
        },
        {
            "chunk_id": "doc_2",
            "text": "Zero trust secret signing keys",
            "metadata": {"tenant_id": "org-1", "min_role": "admin"},
        },
        {
            "chunk_id": "doc_3",
            "text": "Zero trust competitor tenant data",
            "metadata": {"tenant_id": "org-2", "min_role": "viewer"},
        },
    ]

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        eval_resp = await client.post(
            "/v1/rag/policy/evaluate",
            json={
                "principal_id": "analyst-7",
                "tenant_id": "org-1",
                "role": "analyst",
                "chunks": corpus,
            },
        )
        assert eval_resp.status_code == 200
        eval_data = eval_resp.json()
        assert eval_data["authorized_count"] == 1
        assert eval_data["denied_count"] == 2

        ret_resp = await client.post(
            "/v1/rag/retrieve/acl",
            json={
                "query": "zero trust vector architecture",
                "principal_id": "analyst-7",
                "tenant_id": "org-1",
                "role": "analyst",
                "top_k": 5,
                "corpus": corpus,
            },
        )
        assert ret_resp.status_code == 200
        ret_data = ret_resp.json()
        assert ret_data["pruned_unauthorized"] == 2
        assert len(ret_data["results"]) == 1
        assert ret_data["results"][0]["chunk_id"] == "doc_1"

        tel_resp = await client.get("/v1/rag/policy/telemetry")
        assert tel_resp.status_code == 200
        assert tel_resp.json()["policy"]["total_chunks_denied"] >= 4
