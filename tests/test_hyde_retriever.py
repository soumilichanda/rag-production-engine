"""Async pytest suite for Phase 47: HyDEQueryBridgeRetriever & Gateway Endpoints."""

import httpx
import pytest

from app.main import app
from app.retrieval.hyde_retriever import HyDEQueryBridgeRetriever


@pytest.mark.asyncio
async def test_hyde_bridge_synthesizes_passages_and_ranks_domain_match():
    retriever = HyDEQueryBridgeRetriever(
        embedding_dim=32, num_hypotheticals=3, hyde_weight=0.8
    )
    retriever.index_batch(
        [
            {
                "chunk_id": "c_latency",
                "parent_id": "sec_perf",
                "text": "Our production architecture guarantees p50 and p95 tail latency SLAs in milliseconds with high throughput.",
                "metadata": {"topic": "performance"},
            },
            {
                "chunk_id": "c_wal",
                "parent_id": "sec_storage",
                "text": "Write-ahead logging uses CRC32 checksum frames and periodic checkpoint compaction for crash recovery.",
                "metadata": {"topic": "storage"},
            },
        ]
    )

    result = await retriever.retrieve("What is the latency?", top_k=2)

    assert len(result["hypothetical_passages"]) == 3
    assert result["results"][0]["chunk_id"] == "c_latency"
    assert result["results"][0]["parent_id"] == "sec_perf"
    assert "blended_score" in result["results"][0]
    assert retriever.stats()["total_queries"] == 1


@pytest.mark.asyncio
async def test_hyde_custom_generator_callback():
    async def custom_gen(query: str, k: int) -> list[str]:
        return [
            f"Custom hypothetical answer {i} for {query} using hnsw cosine hypersphere"
            for i in range(k)
        ]

    retriever = HyDEQueryBridgeRetriever(num_hypotheticals=2, generator_fn=custom_gen)
    retriever.index_document(
        "c_vec", "HNSW index searches normalized cosine hypersphere embeddings."
    )

    out = await retriever.retrieve("vector search", top_k=1)
    assert len(out["hypothetical_passages"]) == 2
    assert "Custom hypothetical answer 0" in out["hypothetical_passages"][0]
    assert out["results"][0]["chunk_id"] == "c_vec"


@pytest.mark.asyncio
async def test_hyde_gateway_endpoints_end_to_end():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/v1/retrieve/hyde/ingest",
            json={
                "documents": [
                    {
                        "chunk_id": "hyde_doc_1",
                        "parent_id": "parent_guardrails",
                        "text": "PII redaction and output safety guardrails enforce compliance audit policies.",
                    },
                    {
                        "chunk_id": "hyde_doc_2",
                        "parent_id": "parent_cache",
                        "text": "Tenant semantic cache isolates LRU eviction and TTL expiration budgets.",
                    },
                ]
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["indexed"] == 2

        query_resp = await client.post(
            "/v1/retrieve/hyde",
            json={
                "query": "How does safety compliance work?",
                "top_k": 2,
                "hyde_weight": 0.75,
            },
        )
        assert query_resp.status_code == 200
        body = query_resp.json()
        assert body["results"][0]["chunk_id"] == "hyde_doc_1"

        telem_resp = await client.get("/v1/retrieval/hyde/telemetry")
        assert telem_resp.status_code == 200
        assert telem_resp.json()["hyde"]["total_queries"] >= 1
