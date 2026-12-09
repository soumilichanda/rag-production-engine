"""
app/core/stream_provenance_guard.py
Phase 56: Token-Level Output Streaming Watermarking, Provenance Signatures & Hallucination Circuit Breaker.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "as",
    "and",
    "or",
    "but",
    "if",
    "then",
    "than",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "from",
    "into",
    "over",
    "after",
    "before",
    "between",
    "can",
    "will",
    "would",
    "should",
    "could",
    "has",
    "have",
    "had",
    "do",
    "does",
}

_TOKEN_RE = re.compile(r"[a-z0-9_=-]+")


def _extract_content_terms(text: str) -> list[str]:
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


@dataclass
class StreamFrame:
    index: int
    token: str
    grounded: bool
    cumulative_grounding_score: float
    ungrounded_drift: float
    matched_chunk_ids: list[str]
    watermark_signature: str
    circuit_tripped: bool = False
    event_type: str = "token"


class StreamProvenanceGuard:
    """
    Verifies streamed answer tokens against retrieved evidence spans in real time,
    attaches rolling HMAC-SHA256 provenance watermarks to every emitted frame, and
    trips a mid-stream circuit breaker when ungrounded drift exceeds threshold.
    """

    def __init__(
        self,
        secret_key: str = "rag-prod-provenance-key-v56",
        max_drift_threshold: float = 0.45,
        min_content_tokens_before_trip: int = 4,
    ) -> None:
        if not 0.0 <= max_drift_threshold <= 1.0:
            raise ValueError("max_drift_threshold must be within [0.0, 1.0]")
        self._secret_bytes = secret_key.encode("utf-8")
        self.max_drift_threshold = float(max_drift_threshold)
        self.min_content_tokens_before_trip = max(
            1, int(min_content_tokens_before_trip)
        )
        self._lock = threading.RLock()

        # Longitudinal telemetry counters
        self._total_streams = 0
        self._completed_streams = 0
        self._tripped_streams = 0
        self._total_tokens_emitted = 0
        self._total_watermarks_signed = 0
        self._grounding_sum = 0.0

    def _build_evidence_vocab(
        self, contexts: list[dict[str, Any]]
    ) -> dict[str, list[str]]:
        term_to_chunks: dict[str, list[str]] = {}
        for idx, ctx in enumerate(contexts):
            chunk_id = str(ctx.get("chunk_id") or f"ctx_{idx}")
            text = str(ctx.get("text") or "")
            for term in set(_extract_content_terms(text)):
                term_to_chunks.setdefault(term, []).append(chunk_id)
        return term_to_chunks

    def _sign_frame(
        self,
        stream_id: str,
        index: int,
        token: str,
        prev_sig: str,
        chunk_ids: list[str],
    ) -> str:
        payload = (
            f"{stream_id}|{index}|{token}|{prev_sig}|{','.join(sorted(chunk_ids))}"
        )
        return hmac.new(
            self._secret_bytes, payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()[:24]

    def verify_watermark_chain(
        self, stream_id: str, frames: list[dict[str, Any]]
    ) -> bool:
        """Verify cryptographic integrity of a recorded watermarked token stream."""
        prev_sig = "GENESIS"
        for frame in frames:
            if frame.get("event_type") != "token":
                continue
            expected = self._sign_frame(
                stream_id=stream_id,
                index=int(frame["index"]),
                token=str(frame["token"]),
                prev_sig=prev_sig,
                chunk_ids=list(frame.get("matched_chunk_ids", [])),
            )
            if not hmac.compare_digest(
                expected, str(frame.get("watermark_signature", ""))
            ):
                return False
            prev_sig = expected
        return True

    def guard_stream(
        self,
        stream_id: str,
        tokens: Iterable[str],
        contexts: list[dict[str, Any]],
        max_drift_threshold: float | None = None,
        min_content_tokens_before_trip: int | None = None,
    ) -> dict[str, Any]:
        """
        Process an iterable token stream against retrieved evidence contexts.
        Emits watermarked frames and trips the hallucination circuit breaker if
        ungrounded drift exceeds the configured threshold after warm-up.
        """
        start_time = time.perf_counter()
        drift_limit = (
            float(max_drift_threshold)
            if max_drift_threshold is not None
            else self.max_drift_threshold
        )
        warmup_tokens = (
            max(1, int(min_content_tokens_before_trip))
            if min_content_tokens_before_trip is not None
            else self.min_content_tokens_before_trip
        )

        evidence_vocab = self._build_evidence_vocab(contexts)
        emitted_frames: list[dict[str, Any]] = []
        all_matched_chunks: set[str] = set()

        total_content_terms = 0
        grounded_content_terms = 0
        prev_sig = "GENESIS"
        circuit_tripped = False
        trip_reason: str | None = None
        final_grounding = 1.0

        for idx, token in enumerate(tokens):
            terms = _extract_content_terms(token)
            matched_chunks: set[str] = set()
            token_grounded = True

            if terms:
                token_hits = 0
                for term in terms:
                    total_content_terms += 1
                    if term in evidence_vocab:
                        grounded_content_terms += 1
                        token_hits += 1
                        matched_chunks.update(evidence_vocab[term])
                        all_matched_chunks.update(evidence_vocab[term])
                token_grounded = token_hits > 0

            if total_content_terms > 0:
                final_grounding = grounded_content_terms / total_content_terms
            else:
                final_grounding = 1.0

            ungrounded_drift = round(max(0.0, 1.0 - final_grounding), 4)
            grounding_rounded = round(final_grounding, 4)

            if total_content_terms >= warmup_tokens and ungrounded_drift > drift_limit:
                circuit_tripped = True
                trip_reason = (
                    f"Hallucination circuit breaker tripped at token {idx}: "
                    f"ungrounded_drift={ungrounded_drift:.4f} > threshold={drift_limit:.4f}"
                )
                trip_sig = self._sign_frame(
                    stream_id=stream_id,
                    index=idx,
                    token="[CIRCUIT_BREAKER_TRIPPED]",
                    prev_sig=prev_sig,
                    chunk_ids=[],
                )
                emitted_frames.append(
                    {
                        "index": idx,
                        "token": "[CIRCUIT_BREAKER_TRIPPED]",
                        "grounded": False,
                        "cumulative_grounding_score": grounding_rounded,
                        "ungrounded_drift": ungrounded_drift,
                        "matched_chunk_ids": [],
                        "watermark_signature": trip_sig,
                        "circuit_tripped": True,
                        "event_type": "circuit_breaker",
                    }
                )
                break

            sig = self._sign_frame(
                stream_id=stream_id,
                index=idx,
                token=token,
                prev_sig=prev_sig,
                chunk_ids=list(matched_chunks),
            )
            prev_sig = sig

            emitted_frames.append(
                {
                    "index": idx,
                    "token": token,
                    "grounded": token_grounded,
                    "cumulative_grounding_score": grounding_rounded,
                    "ungrounded_drift": ungrounded_drift,
                    "matched_chunk_ids": sorted(matched_chunks),
                    "watermark_signature": sig,
                    "circuit_tripped": False,
                    "event_type": "token",
                }
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        token_frames = [f for f in emitted_frames if f["event_type"] == "token"]
        reconstructed_text = "".join(f["token"] for f in token_frames)

        with self._lock:
            self._total_streams += 1
            if circuit_tripped:
                self._tripped_streams += 1
            else:
                self._completed_streams += 1
            self._total_tokens_emitted += len(token_frames)
            self._total_watermarks_signed += len(emitted_frames)
            self._grounding_sum += final_grounding

        return {
            "stream_id": stream_id,
            "circuit_state": "OPEN" if circuit_tripped else "CLOSED",
            "circuit_tripped": circuit_tripped,
            "trip_reason": trip_reason,
            "emitted_token_count": len(token_frames),
            "final_grounding_score": round(final_grounding, 4),
            "final_ungrounded_drift": round(max(0.0, 1.0 - final_grounding), 4),
            "cited_chunk_ids": sorted(all_matched_chunks),
            "terminal_watermark_signature": prev_sig,
            "reconstructed_text": reconstructed_text,
            "frames": emitted_frames,
            "latency_ms": elapsed_ms,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_grounding = (
                round(self._grounding_sum / self._total_streams, 4)
                if self._total_streams > 0
                else 1.0
            )
            return {
                "total_streams": self._total_streams,
                "completed_streams": self._completed_streams,
                "tripped_streams": self._tripped_streams,
                "total_tokens_emitted": self._total_tokens_emitted,
                "total_watermarks_signed": self._total_watermarks_signed,
                "avg_grounding_score": avg_grounding,
                "max_drift_threshold": self.max_drift_threshold,
            }
