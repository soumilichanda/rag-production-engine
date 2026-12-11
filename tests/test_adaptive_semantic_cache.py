"""Async pytest suite for Phase 58: Adaptive Semantic Cache Warming, Intent Clustering & TTL Eviction."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.adaptive_semantic_cache import AdaptiveSemanticCacheEngine
from app.main import app


def test_semantic_hit_and_tenant_isolation() -> None:
    cache = AdaptiveSemanticCacheEngine(
        similarity_threshold=0.75, base_ttl_seconds=120.0
    )
    cache.store(
        tenant_id="tenant-alpha",
        query="How does HNSW vector indexing work?",
        payload={"answer": "HNSW builds navigable small-world layers."},
        now=100.0,
    )

    hit = cache.lookup(
        tenant_id="tenant-alpha",
        query="How does HNSW vector indexing operate?",
        now=105.0,
    )
    assert hit["hit"] is True
    assert hit["payload"]["answer"] == "HNSW builds navigable small-world layers."

    miss = cache.lookup(
        tenant_id="tenant-beta",
        query="How does HNSW vector indexing work?",
        now=105.0,
    )
    assert miss["hit"] is False


def test_adaptive_ttl_reinforcement_and_expiration() -> None:
    cache = AdaptiveSemanticCacheEngine(
        similarity_threshold=0.85,
        base_ttl_seconds=50.0,
        max_ttl_seconds=500.0,
    )
    cache.store(
        tenant_id="t1",
        query="Explain Reciprocal Rank Fusion",
        payload={"answer": "RRF fuses ranked candidate lists."},
        now=1000.0,
    )

    hit1 = cache.lookup(
        tenant_id="t1", query="Explain Reciprocal Rank Fusion", now=1020.0
    )
    assert hit1["hit"] is True
    assert hit1["ttl_remaining_s"] > 50.0

    hit2 = cache.lookup(
        tenant_id="t1", query="Explain Reciprocal Rank Fusion", now=1065.0
    )
    assert hit2["hit"] is True

    expired = cache.lookup(
        tenant_id="t1", query="Explain Reciprocal Rank Fusion", now=1300.0
    )
    assert expired["hit"] is False
    assert cache.stats()["evictions_ttl"] >= 1


def test_intent_clustering_and_prewarming() -> None:
    cache = AdaptiveSemanticCacheEngine(
        similarity_threshold=0.85, cluster_threshold=0.70
    )

    cache.lookup(tenant_id="org-1", query="What is zero trust RBAC?", now=10.0)
    cache.lookup(tenant_id="org-1", query="What is zero trust RBAC policy?", now=11.0)

    warm_report = cache.warm_intent_clusters(
        tenant_id="org-1",
        resolver_fn=lambda q: {"answer": f"Resolved: {q}"},
        top_n_clusters=3,
        min_cluster_queries=2,
        now=12.0,
    )
    assert warm_report["warmed_clusters"] == 1

    post_warm = cache.lookup(
        tenant_id="org-1", query="What is zero trust RBAC?", now=13.0
    )
    assert post_warm["hit"] is True
    assert "Resolved:" in post_warm["payload"]["answer"]


@pytest.mark.asyncio
async def test_phase58_gateway_cache_lookup_warm_and_telemetry() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        warm_resp = await client.post(
            "/v1/rag/cache/warm",
            json={
                "tenant_id": "acme-corp",
                "seed_queries": [
                    "How does semantic cache warming reduce tail latency?"
                ],
                "top_n_clusters": 2,
                "min_cluster_queries": 1,
            },
        )
        assert warm_resp.status_code == 200
        assert warm_resp.json()["warmed_clusters"] >= 1

        lookup_resp = await client.post(
            "/v1/rag/cache/lookup",
            json={
                "tenant_id": "acme-corp",
                "query": "How does semantic cache warming reduce tail latency?",
            },
        )
        assert lookup_resp.status_code == 200
        assert lookup_resp.json()["hit"] is True

        telem_resp = await client.get("/v1/rag/cache/adaptive/telemetry")
        assert telem_resp.status_code == 200
        body = telem_resp.json()
        assert body["status"] == "operational"
        assert body["adaptive_cache"]["hits"] >= 1
