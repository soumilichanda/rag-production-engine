"""Async pytest suite for Phase 48: Maximal Marginal Relevance (MMR) Diversity Reranking."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.retrieval.mmr_reranker import MMRDiversityReranker


def test_mmr_suppresses_near_duplicate_chunks_and_boosts_diversity():
    reranker = MMRDiversityReranker(
        default_lambda=0.55, redundancy_alert_threshold=0.75
    )
    query = "distributed vector database indexing latency"

    candidates = [
        {
            "chunk_id": "dup_1",
            "text": "Distributed vector database indexing latency scales sub-linearly with HNSW graphs.",
            "score": 0.95,
        },
        {
            "chunk_id": "dup_2",
            "text": "Distributed vector database indexing latency scales sub-linearly with HNSW graph layers.",
            "score": 0.94,
        },
        {
            "chunk_id": "dup_3",
            "text": "Distributed vector database indexing latency scales sub-linearly using HNSW graphs.",
            "score": 0.93,
        },
        {
            "chunk_id": "diverse_quant",
            "text": "Product quantization compresses vector database memory footprint while keeping low query latency.",
            "score": 0.86,
        },
    ]

    result = reranker.rerank(
        query=query, candidates=candidates, top_k=2, lambda_mult=0.50
    )

    selected_ids = [r["chunk_id"] for r in result["results"]]
    assert selected_ids[0] == "dup_1"
    assert selected_ids[1] == "diverse_quant"
    assert (
        result["avg_pairwise_similarity_after"]
        < result["avg_pairwise_similarity_before"]
    )
    assert result["diversity_gain"] > 0.0
    assert result["suppressed_redundant_count"] >= 1


def test_mmr_lambda_boundary_pure_relevance_vs_diversity():
    reranker = MMRDiversityReranker()
    query = "kubernetes pod autoscaling"
    candidates = [
        {
            "chunk_id": "c1",
            "text": "Kubernetes pod autoscaling via HPA CPU metrics.",
            "score": 0.96,
        },
        {
            "chunk_id": "c2",
            "text": "Kubernetes pod autoscaling with HPA CPU utilization.",
            "score": 0.95,
        },
        {
            "chunk_id": "c3",
            "text": "KEDA event-driven pod autoscaling from Kafka queue lag.",
            "score": 0.82,
        },
    ]

    pure_rel = reranker.rerank(
        query=query, candidates=candidates, top_k=2, lambda_mult=1.0
    )
    diverse = reranker.rerank(
        query=query, candidates=candidates, top_k=2, lambda_mult=0.45
    )

    assert [r["chunk_id"] for r in pure_rel["results"]] == ["c1", "c2"]
    assert [r["chunk_id"] for r in diverse["results"]] == ["c1", "c3"]


@pytest.mark.asyncio
async def test_mmr_gateway_endpoints_and_telemetry():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/rerank/mmr",
            json={
                "query": "semantic cache eviction policies",
                "top_k": 2,
                "lambda_mult": 0.55,
                "candidates": [
                    {
                        "chunk_id": "m1",
                        "text": "Semantic cache eviction policies combine LRU ordering with TTL expiration.",
                        "score": 0.92,
                    },
                    {
                        "chunk_id": "m2",
                        "text": "Semantic cache eviction policies combine LRU ordering and TTL expiration.",
                        "score": 0.91,
                    },
                    {
                        "chunk_id": "m3",
                        "text": "Tag-based cache invalidation purges stale tenant embeddings on document updates.",
                        "score": 0.84,
                    },
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["selected_count"] == 2
        assert [r["chunk_id"] for r in body["results"]] == ["m1", "m3"]

        telem = await client.get("/v1/rerank/mmr/telemetry")
        assert telem.status_code == 200
        t_data = telem.json()
        assert t_data["status"] == "operational"
        assert t_data["mmr"]["total_requests"] >= 1
