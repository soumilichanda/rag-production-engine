"""
Phase 50: End-to-End Unified RAG Pipeline Orchestrator & Production Milestone Telemetry.

Unites:
  1. Pre-flight policy guardrails & PII redaction
  2. Adaptive multi-hop query decomposition
  3. Hybrid RRF (Dense + BM25 + HyDE) + MMR diversity retrieval
  4. Salience-weighted contextual compression & token budget packing
  5. Grounded answer synthesis with inline citations & faithfulness scoring
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

from app.retrieval.hybrid_orchestrator import HybridRRFOrchestrator

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("SECRET", re.compile(r"\b(?:sk-[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{16})\b")),
]

_BLOCKED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(?:system\s+prompt|api[_\s]?key|secret)", re.IGNORECASE),
    re.compile(r"exfiltrate\s+(?:credentials|tokens|database)", re.IGNORECASE),
]

_DECOMPOSE_SPLIT = re.compile(
    r"\s*(?:\bvs\.?\b|\bversus\b|\band\b|\bwhile\b|\bwhereas\b|;|\?\s+)\s*",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the",
    "is",
    "are",
    "was",
    "were",
    "a",
    "an",
    "of",
    "to",
    "in",
    "for",
    "on",
    "with",
    "as",
    "by",
    "at",
    "from",
    "or",
    "and",
    "how",
    "what",
    "why",
    "when",
    "does",
    "do",
    "did",
    "can",
    "could",
    "would",
    "should",
    "it",
    "this",
    "that",
}


class ProductionRAGOrchestrator:
    """End-to-end production RAG pipeline uniting guardrails, decomposition, RRF, compression & citations."""

    def __init__(
        self,
        hybrid_orchestrator: HybridRRFOrchestrator | None = None,
        max_context_tokens: int = 320,
        grounding_threshold: float = 0.45,
    ) -> None:
        self.hybrid_orchestrator = hybrid_orchestrator or HybridRRFOrchestrator(
            rrf_k=60
        )
        self.max_context_tokens = max_context_tokens
        self.grounding_threshold = grounding_threshold

        self._lock = threading.RLock()
        self._total_queries = 0
        self._blocked_queries = 0
        self._decomposed_queries = 0
        self._pii_redactions = 0
        self._grounding_scores: list[float] = []
        self._latencies_ms: list[float] = []

    def _redact_pii(self, text: str) -> tuple[str, int]:
        redacted = text
        count = 0
        for label, pattern in _PII_PATTERNS:
            redacted, n = pattern.subn(f"[REDACTED_{label}]", redacted)
            count += n
        return redacted, count

    def _check_policy(self, query: str) -> tuple[bool, str | None]:
        for pattern in _BLOCKED_PATTERNS:
            if pattern.search(query):
                return False, f"Blocked by safety policy: matched '{pattern.pattern}'"
        return True, None

    def decompose_query(self, query: str, max_sub_queries: int = 4) -> list[str]:
        cleaned = query.strip().rstrip("?")
        parts = [
            p.strip() for p in _DECOMPOSE_SPLIT.split(cleaned) if len(p.strip()) >= 4
        ]
        if len(parts) <= 1:
            return [query.strip()]
        deduped: list[str] = []
        seen: set[str] = set()
        for part in parts:
            key = part.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(part)
            if len(deduped) >= max_sub_queries:
                break
        return deduped if len(deduped) > 1 else [query.strip()]

    def _compress_chunks(
        self, query: str, chunks: list[dict[str, Any]], max_tokens: int
    ) -> list[dict[str, Any]]:
        q_terms = {
            w.lower()
            for w in re.findall(r"[a-zA-Z0-9_]+", query)
            if w.lower() not in _STOPWORDS
        }
        compressed: list[dict[str, Any]] = []
        used_tokens = 0

        for chunk in chunks:
            raw_text = str(chunk.get("text", "")).strip()
            sentences = [
                s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_text) if s.strip()
            ]
            if not sentences:
                sentences = [raw_text]

            scored_sents: list[tuple[float, int, str]] = []
            for idx, sent in enumerate(sentences):
                words = set(re.findall(r"[a-zA-Z0-9_]+", sent.lower()))
                overlap = len(words & q_terms) / max(len(q_terms), 1)
                scored_sents.append((overlap, -idx, sent))

            scored_sents.sort(reverse=True)
            chosen_indices: list[int] = []
            local_tokens = 0
            for _, neg_idx, sent in scored_sents:
                tok_len = len(sent.split())
                if used_tokens + local_tokens + tok_len <= max_tokens:
                    chosen_indices.append(-neg_idx)
                    local_tokens += tok_len

            if not chosen_indices:
                continue

            chosen_indices.sort()
            packed_text = " ".join(sentences[i] for i in chosen_indices)
            used_tokens += local_tokens
            compressed.append(
                {
                    **chunk,
                    "compressed_text": packed_text,
                    "token_count": local_tokens,
                }
            )
            if used_tokens >= max_tokens:
                break

        return compressed

    def _compute_grounding(self, answer: str, contexts: list[str]) -> float:
        ans_terms = {
            w.lower()
            for w in re.findall(r"[a-zA-Z0-9_]+", answer)
            if w.lower() not in _STOPWORDS and not w.lower().startswith("chunk")
        }
        if not ans_terms:
            return 1.0
        ctx_terms: set[str] = set()
        for ctx in contexts:
            ctx_terms.update(
                w.lower()
                for w in re.findall(r"[a-zA-Z0-9_]+", ctx)
                if w.lower() not in _STOPWORDS
            )
        if not ctx_terms:
            return 0.0
        return round(len(ans_terms & ctx_terms) / len(ans_terms), 4)

    def execute(
        self,
        query: str,
        top_k: int = 4,
        enable_decomposition: bool = True,
        enable_compression: bool = True,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
        max_context_tokens: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_query = query.strip()
        if not raw_query:
            raise ValueError("query must not be empty")

        allowed, block_reason = self._check_policy(raw_query)
        if not allowed:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._total_queries += 1
                self._blocked_queries += 1
                self._latencies_ms.append(elapsed_ms)
            return {
                "status": "blocked",
                "blocked": True,
                "reason": block_reason,
                "query": raw_query,
                "latency_ms": round(elapsed_ms, 3),
            }

        sanitized_query, query_redactions = self._redact_pii(raw_query)
        sub_queries = (
            self.decompose_query(sanitized_query)
            if enable_decomposition
            else [sanitized_query]
        )
        is_decomposed = len(sub_queries) > 1

        merged_candidates: dict[str, dict[str, Any]] = {}
        hit_counts: dict[str, int] = {}

        for sq in sub_queries:
            res = self.hybrid_orchestrator.search(
                query=sq,
                top_k=top_k,
                enable_dense=True,
                enable_bm25=True,
                enable_hyde=True,
                use_mmr=use_mmr,
                mmr_lambda=mmr_lambda,
            )
            for item in res.get("results", []):
                cid = item["chunk_id"]
                hit_counts[cid] = hit_counts.get(cid, 0) + 1
                if cid not in merged_candidates:
                    merged_candidates[cid] = dict(item)
                else:
                    merged_candidates[cid]["rrf_score"] = max(
                        merged_candidates[cid]["rrf_score"], item["rrf_score"]
                    )

        ranked_chunks = sorted(
            merged_candidates.values(),
            key=lambda c: (
                c["rrf_score"] * (1.0 + 0.15 * (hit_counts[c["chunk_id"]] - 1))
            ),
            reverse=True,
        )[:top_k]

        total_redactions = query_redactions
        for chunk in ranked_chunks:
            clean_txt, n_red = self._redact_pii(str(chunk.get("text", "")))
            chunk["text"] = clean_txt
            total_redactions += n_red

        token_cap = max_context_tokens or self.max_context_tokens
        if enable_compression:
            packed_chunks = self._compress_chunks(
                sanitized_query, ranked_chunks, token_cap
            )
        else:
            packed_chunks = [
                {
                    **c,
                    "compressed_text": c["text"],
                    "token_count": len(str(c["text"]).split()),
                }
                for c in ranked_chunks
            ]

        if packed_chunks:
            evidence_segments = [
                f"{c['compressed_text'].rstrip('.')} [{c['chunk_id']}]."
                for c in packed_chunks
            ]
            answer = " ".join(evidence_segments)
        else:
            answer = "No grounded context chunks available for the requested query."

        answer, ans_redactions = self._redact_pii(answer)
        total_redactions += ans_redactions

        grounding_score = self._compute_grounding(
            answer, [c["compressed_text"] for c in packed_chunks]
        )
        grounded = bool(packed_chunks) and grounding_score >= self.grounding_threshold

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._total_queries += 1
            if is_decomposed:
                self._decomposed_queries += 1
            self._pii_redactions += total_redactions
            self._grounding_scores.append(grounding_score)
            self._latencies_ms.append(elapsed_ms)

        return {
            "status": "completed",
            "blocked": False,
            "query": sanitized_query,
            "decomposed": is_decomposed,
            "sub_queries": sub_queries,
            "answer": answer,
            "citations": [
                {
                    "chunk_id": c["chunk_id"],
                    "rrf_score": round(float(c["rrf_score"]), 6),
                    "contributing_stages": c.get("contributing_stages", []),
                    "token_count": c["token_count"],
                }
                for c in packed_chunks
            ],
            "grounding": {
                "score": grounding_score,
                "threshold": self.grounding_threshold,
                "grounded": grounded,
            },
            "safety": {
                "pii_redactions": total_redactions,
                "policy_passed": True,
            },
            "context_tokens_used": sum(c["token_count"] for c in packed_chunks),
            "latency_ms": round(elapsed_ms, 3),
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_grounding = (
                sum(self._grounding_scores) / len(self._grounding_scores)
                if self._grounding_scores
                else 0.0
            )
            avg_latency = (
                sum(self._latencies_ms) / len(self._latencies_ms)
                if self._latencies_ms
                else 0.0
            )
            return {
                "milestone": "Phase 50 — End-to-End Unified RAG Pipeline",
                "total_queries": self._total_queries,
                "blocked_queries": self._blocked_queries,
                "decomposed_queries": self._decomposed_queries,
                "total_pii_redactions": self._pii_redactions,
                "avg_grounding_score": round(avg_grounding, 4),
                "avg_latency_ms": round(avg_latency, 3),
                "hybrid_retriever": self.hybrid_orchestrator.stats(),
            }
