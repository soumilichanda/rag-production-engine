"""Async verification suite for Phase 56: Token-Level Output Streaming Watermarking & Hallucination Circuit Breaker."""

import httpx
import pytest

from app.main import app


@pytest.mark.asyncio
async def test_grounded_stream_completes_with_valid_watermark_chain():
    transport = httpx.ASGITransport(app=app)
    contexts = [
        {
            "chunk_id": "chk_rrf_01",
            "text": "Reciprocal Rank Fusion merges BM25 lexical rankings with dense cosine vectors using k=60.",
        }
    ]
    tokens = [
        "Reciprocal ",
        "Rank ",
        "Fusion ",
        "merges ",
        "BM25 ",
        "lexical ",
        "rankings ",
        "with ",
        "dense ",
        "cosine ",
        "vectors.",
    ]
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/rag/stream/guarded",
            json={
                "stream_id": "stream-grounded-01",
                "tokens": tokens,
                "contexts": contexts,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["circuit_state"] == "CLOSED"
        assert body["circuit_tripped"] is False
        assert body["final_grounding_score"] >= 0.85
        assert "chk_rrf_01" in body["cited_chunk_ids"]
        assert body["emitted_token_count"] == len(tokens)

        verify_resp = await client.post(
            "/v1/rag/stream/verify-watermark",
            json={
                "stream_id": "stream-grounded-01",
                "frames": body["frames"],
            },
        )
        assert verify_resp.status_code == 200
        assert verify_resp.json()["watermark_chain_valid"] is True


@pytest.mark.asyncio
async def test_ungrounded_hallucination_drift_trips_circuit_breaker_mid_stream():
    transport = httpx.ASGITransport(app=app)
    contexts = [
        {
            "chunk_id": "chk_wal_02",
            "text": "Write-ahead logging persists mutation frames sequentially before index checkpointing.",
        }
    ]
    hallucinated_tokens = [
        "Quantum ",
        "blockchain ",
        "satellites ",
        "orchestrate ",
        "lunar ",
        "cryptography ",
        "automatically ",
        "forever.",
    ]
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/rag/stream/guarded",
            json={
                "stream_id": "stream-drift-02",
                "tokens": hallucinated_tokens,
                "contexts": contexts,
                "max_drift_threshold": 0.40,
                "min_content_tokens_before_trip": 4,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["circuit_state"] == "OPEN"
        assert body["circuit_tripped"] is True
        assert body["emitted_token_count"] < len(hallucinated_tokens)
        assert body["frames"][-1]["event_type"] == "circuit_breaker"
        assert body["frames"][-1]["token"] == "[CIRCUIT_BREAKER_TRIPPED]"


@pytest.mark.asyncio
async def test_tampered_watermark_frame_fails_verification():
    transport = httpx.ASGITransport(app=app)
    contexts = [
        {
            "chunk_id": "chk_1",
            "text": "HNSW graph index accelerates approximate nearest neighbor search.",
        }
    ]
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/rag/stream/guarded",
            json={
                "stream_id": "stream-tamper-03",
                "tokens": ["HNSW ", "graph ", "index ", "accelerates ", "search."],
                "contexts": contexts,
            },
        )
        frames = resp.json()["frames"]
        frames[1]["token"] = "TAMPERED "

        verify_resp = await client.post(
            "/v1/rag/stream/verify-watermark",
            json={
                "stream_id": "stream-tamper-03",
                "frames": frames,
            },
        )
        assert verify_resp.status_code == 200
        assert verify_resp.json()["watermark_chain_valid"] is False

        telemetry = await client.get("/v1/rag/stream/telemetry")
        assert telemetry.status_code == 200
        assert telemetry.json()["streaming_guard"]["total_streams"] >= 3
