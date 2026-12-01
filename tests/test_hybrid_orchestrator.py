"""Async integration & unit test suite for Phase 49 HybridRRFOrchestrator."""

import httpx
import pytest

from app.main import app
from app.retrieval.hybrid_orchestrator import HybridRRFOrchestrator


def test_hybrid_rrf_orchestrator_fusion_and_mmr():
    orchestrator = HybridRRFOrchestrator(rrf_k=60)
    orchestrator.ingest_documents(
        [
            {
                "chunk_id": "doc_rrf_1",
                "text": "Reciprocal Rank Fusion combines dense semantic search and BM25 lexical rankings.",
                "metadata": {"topic": "retrieval"},
            },
            {
                "chunk_id": "doc_rrf_dup",
                "text": "Reciprocal Rank Fusion combines dense semantic search and BM25 lexical rankings.",
                "metadata": {"topic": "retrieval_dup"},
            },
            {
                "chunk_id": "doc_mmr_2",
                "text": "Maximal Marginal Relevance penalizes redundant chunks to maximize context diversity.",
                "metadata": {"topic": "reranking"},
            },
            {
                "chunk_id": "doc_hyde_3",
                "text": "HyDE generates hypothetical answer passages to bridge query-to-document vocabulary gaps.",
                "metadata": {"topic": "hyde"},
            },
        ]
    )

    res = orchestrator.search(
        query="How does Reciprocal Rank Fusion combine BM25 and dense retrieval?",
        top_k=3,
        enable_dense=True,
        enable_bm25=True,
        enable_hyde=True,
        use_mmr=True,
        mmr_lambda=0.65,
    )

    assert res["active_stages"] == ["bm25", "dense", "hyde"]
    assert res["mmr_applied"] is True
    assert len(res["results"]) == 3
    top_hit = res["results"][0]
    assert top_hit["chunk_id"] == "doc_rrf_1"
    assert set(top_hit["contributing_stages"]) == {"bm25", "dense", "hyde"}


@pytest.mark.anyio
async def test_hybrid_pipeline_gateway_endpoints():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/v1/retrieve/hybrid-pipeline/ingest",
            json={
                "documents": [
                    {
                        "chunk_id": "gw_1",
                        "text": "FastAPI async gateway routes hybrid RRF search with sub-millisecond latency.",
                        "metadata": {"source": "gateway"},
                    },
                    {
                        "chunk_id": "gw_2",
                        "text": "BM25 exact keyword matching captures SKU codes and function identifiers.",
                        "metadata": {"source": "lexical"},
                    },
                ]
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["indexed_count"] == 2

        search_resp = await client.post(
            "/v1/retrieve/hybrid-pipeline",
            json={
                "query": "BM25 keyword matching SKU codes",
                "top_k": 2,
                "enable_dense": True,
                "enable_bm25": True,
                "enable_hyde": False,
                "use_mmr": False,
            },
        )
        assert search_resp.status_code == 200
        body = search_resp.json()
        assert body["active_stages"] == ["bm25", "dense"]
        assert body["results"][0]["chunk_id"] == "gw_2"

        telem_resp = await client.get("/v1/retrieval/hybrid-pipeline/telemetry")
        assert telem_resp.status_code == 200
        assert telem_resp.json()["hybrid_pipeline"]["total_queries"] >= 1
