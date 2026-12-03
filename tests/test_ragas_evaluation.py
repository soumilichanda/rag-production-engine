"""Async pytest suite for Phase 51: Automated RAGAS-Style Evaluation Harness."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.production_orchestrator import ProductionRAGOrchestrator
from app.evaluation.ragas_harness import RAGEvaluationHarness
from app.main import app


def test_ragas_metrics_high_grounding() -> None:
    harness = RAGEvaluationHarness(pass_threshold=0.70)
    res = harness.evaluate_sample(
        question="How does Reciprocal Rank Fusion combine retrieval stages?",
        ground_truth="Reciprocal Rank Fusion merges dense and BM25 rankings using k=60 reciprocal rank scores.",
        answer="Reciprocal Rank Fusion combines dense and BM25 rankings using reciprocal rank scores with k=60.",
        contexts=[
            "Reciprocal Rank Fusion merges dense semantic and BM25 lexical rankings via 1/(k + rank) with k=60.",
            "MMR reranking penalizes near-duplicate candidate passages.",
        ],
        expected_chunk_ids=["chunk_rrf"],
        retrieved_chunk_ids=["chunk_rrf", "chunk_mmr"],
    )
    metrics = res["metrics"]
    assert metrics["faithfulness"] >= 0.80
    assert metrics["answer_relevance"] >= 0.80
    assert metrics["context_precision"] == 1.0
    assert metrics["context_recall"] >= 0.70
    assert metrics["ragas_score"] >= 0.75
    assert res["passed"] is True


def test_ragas_detects_hallucination_regression() -> None:
    harness = RAGEvaluationHarness(pass_threshold=0.65)
    res = harness.evaluate_sample(
        question="What vector normalization does the store use?",
        ground_truth="The vector store uses L2 unit normalization for cosine similarity.",
        answer="Quantum photonic hardware accelerates relational SQL joins on disk.",
        contexts=[
            "The vector store applies L2 unit normalization for cosine similarity dot products."
        ],
    )
    assert res["metrics"]["faithfulness"] == 0.0
    assert res["metrics"]["ragas_score"] == 0.0
    assert res["passed"] is False


def test_ragas_end_to_end_orchestrator_benchmark() -> None:
    orch = ProductionRAGOrchestrator()
    orch.hybrid_orchestrator.ingest_documents(
        [
            {
                "chunk_id": "doc_hnsw",
                "text": "HNSW hierarchical navigable small world graphs accelerate approximate nearest neighbor vector search.",
            },
            {
                "chunk_id": "doc_hyde",
                "text": "HyDE synthesizes hypothetical answer passages to bridge lexical gaps in dense retrieval.",
            },
        ]
    )
    harness = RAGEvaluationHarness(orchestrator=orch, pass_threshold=0.55)
    report = harness.evaluate_dataset(
        samples=[
            {
                "question": "How does HNSW accelerate vector search?",
                "ground_truth": "HNSW graphs accelerate approximate nearest neighbor vector search.",
                "expected_chunk_ids": ["doc_hnsw"],
            },
            {
                "question": "How does HyDE bridge lexical gaps?",
                "ground_truth": "HyDE synthesizes hypothetical answer passages to bridge lexical gaps.",
                "expected_chunk_ids": ["doc_hyde"],
            },
        ]
    )
    assert report["total_samples"] == 2
    assert report["passed_samples"] == 2
    assert report["pass_rate"] == 1.0
    assert report["summary_metrics"]["ragas_score"] >= 0.55


@pytest.mark.asyncio
async def test_ragas_evaluation_gateway_endpoints() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/v1/rag/ingest",
            json={
                "documents": [
                    {
                        "chunk_id": "eval_c1",
                        "text": "Semantic caching intercepts repeated queries in O(1) time using cosine similarity thresholds.",
                    }
                ]
            },
        )
        assert ingest_resp.status_code == 200

        eval_resp = await client.post(
            "/v1/rag/evaluate",
            json={
                "samples": [
                    {
                        "question": "How does semantic caching intercept repeated queries?",
                        "ground_truth": "Semantic caching intercepts repeated queries in O(1) time using cosine similarity.",
                        "expected_chunk_ids": ["eval_c1"],
                    }
                ],
                "pass_threshold": 0.50,
            },
        )
        assert eval_resp.status_code == 200
        body = eval_resp.json()
        assert body["status"] == "completed"
        assert body["total_samples"] == 1
        assert body["passed_samples"] == 1
        assert body["summary_metrics"]["ragas_score"] >= 0.50

        tel_resp = await client.get("/v1/rag/evaluate/telemetry")
        assert tel_resp.status_code == 200
        tel_data = tel_resp.json()
        assert tel_data["status"] == "operational"
        assert tel_data["evaluation"]["total_eval_runs"] >= 1
