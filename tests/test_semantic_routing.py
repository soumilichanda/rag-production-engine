"""Async pytest suite for Phase 52: Multi-Tenant Semantic Routing, Cache Warmup & Load Benchmarking."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.production_orchestrator import ProductionRAGOrchestrator
from app.core.semantic_router import SemanticPipelineRouter
from app.main import app


def test_semantic_router_intent_classification_profiles() -> None:
    router = SemanticPipelineRouter()

    prof_analytical, _, _ = router.classify_intent(
        "Compare Reciprocal Rank Fusion vs HyDE retrieval and explain trade-offs"
    )
    assert prof_analytical == "analytical_multihop"

    prof_exact, _, _ = router.classify_intent(
        "Debug HTTP 429 error on endpoint /v1/rag/query with SHA-256 token"
    )
    assert prof_exact == "exact_identifier"

    prof_compliance, _, _ = router.classify_intent(
        "Enforce SSN and PII redaction compliance audit policy"
    )
    assert prof_compliance == "compliance_sensitive"


def test_tenant_isolated_cache_warmup_prevents_leakage() -> None:
    orch = ProductionRAGOrchestrator()
    orch.hybrid_orchestrator.ingest_documents(
        [
            {
                "chunk_id": "p52_c1",
                "text": "HNSW graphs accelerate nearest neighbor vector search with logarithmic hops.",
            }
        ]
    )
    router = SemanticPipelineRouter(orchestrator=orch)

    warm_res = router.cache_warmer.warm_queries(
        tenant_id="tenant-alpha",
        queries=["How does HNSW accelerate vector search?"],
        orchestrator=orch,
    )
    assert warm_res["warmed_count"] == 1

    hit_res = router.route_and_execute(
        query="How does HNSW accelerate vector search?",
        tenant_id="tenant-alpha",
    )
    assert hit_res["cache_hit"] is True

    miss_res = router.route_and_execute(
        query="How does HNSW accelerate vector search?",
        tenant_id="tenant-beta",
    )
    assert miss_res["cache_hit"] is False


@pytest.mark.asyncio
async def test_phase52_routing_warmup_and_benchmark_endpoints() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        ingest = await client.post(
            "/v1/rag/ingest",
            json={
                "documents": [
                    {
                        "chunk_id": "p52_doc_1",
                        "text": "Semantic routing dispatches queries to specialized retrieval profiles.",
                    }
                ]
            },
        )
        assert ingest.status_code == 200

        warm = await client.post(
            "/v1/rag/cache/warmup",
            json={
                "tenant_id": "enterprise-org",
                "queries": ["How does semantic routing dispatch queries?"],
            },
        )
        assert warm.status_code == 200
        assert warm.json()["warmed_count"] == 1

        route_resp = await client.post(
            "/v1/rag/route",
            json={
                "tenant_id": "enterprise-org",
                "query": "How does semantic routing dispatch queries?",
            },
        )
        assert route_resp.status_code == 200
        assert route_resp.json()["cache_hit"] is True

        bench_resp = await client.post(
            "/v1/rag/benchmark",
            json={
                "tenant_id": "bench-org",
                "queries": [
                    "How does semantic routing dispatch queries?",
                    "Compare RRF vs HyDE retrieval trade-offs",
                ],
                "iterations": 12,
                "warm_cache_first": True,
            },
        )
        assert bench_resp.status_code == 200
        bench_body = bench_resp.json()
        assert bench_body["status"] == "completed"
        assert bench_body["total_requests"] == 12
        assert bench_body["cache_hit_ratio"] == 1.0
        assert bench_body["latency_ms"]["p95"] >= bench_body["latency_ms"]["p50"]

        tel = await client.get("/v1/rag/route/telemetry")
        assert tel.status_code == 200
        assert tel.json()["status"] == "operational"
        assert tel.json()["routing"]["total_routed"] >= 1
