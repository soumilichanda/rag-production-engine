"""
app/retrieval/hyde_retriever.py
Phase 47: HyDE (Hypothetical Document Embeddings) & Query-to-Document Bridge Retrieval.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_STOPWORDS = {
    "what",
    "is",
    "the",
    "a",
    "an",
    "how",
    "does",
    "do",
    "why",
    "when",
    "where",
    "which",
    "who",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "and",
    "or",
    "from",
    "can",
    "explain",
    "describe",
    "tell",
    "me",
    "about",
}

_DOMAIN_EXPANSIONS: dict[str, list[str]] = {
    "latency": ["p50", "p95", "throughput", "milliseconds", "sla", "tail"],
    "cache": ["lru", "ttl", "eviction", "hit", "invalidation", "tenant"],
    "vector": ["cosine", "embedding", "hypersphere", "similarity", "dimension", "hnsw"],
    "chunk": ["token", "window", "overlap", "boundary", "parent", "section"],
    "graph": ["entity", "relation", "triple", "traversal", "hop", "neighborhood"],
    "safety": ["pii", "redaction", "guardrail", "compliance", "audit", "policy"],
    "wal": ["durability", "crc32", "segment", "checkpoint", "recovery", "compaction"],
    "rerank": ["cross-encoder", "lexical", "fusion", "rrf", "relevance", "score"],
}


def _default_embed(text: str, dim: int = 32) -> np.ndarray:
    """Deterministic L2-normalized n-gram/token projection embedding."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for idx in range(min(len(digest), dim)):
            sign = 1.0 if (digest[idx] & 1) == 0 else -1.0
            vec[idx] += sign * (1.0 + (digest[(idx + 1) % len(digest)] / 255.0))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


@dataclass
class HyDECorpusEntry:
    chunk_id: str
    text: str
    parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None


class HyDEQueryBridgeRetriever:
    """
    Bridges query-to-document semantic vocabulary gaps by synthesizing hypothetical
    declarative answer passages, computing a centroid embedding in document space,
    and scoring corpus candidates via blended HyDE + query cosine similarity.
    """

    def __init__(
        self,
        embedding_dim: int = 32,
        num_hypotheticals: int = 3,
        hyde_weight: float = 0.75,
        embed_fn: Callable[[str], np.ndarray] | None = None,
        generator_fn: Callable[[str, int], list[str] | Awaitable[list[str]]]
        | None = None,
    ) -> None:
        if not 0.0 <= hyde_weight <= 1.0:
            raise ValueError("hyde_weight must be between 0.0 and 1.0")
        self.embedding_dim = embedding_dim
        self.num_hypotheticals = max(1, num_hypotheticals)
        self.hyde_weight = hyde_weight
        self._embed_fn = embed_fn or (lambda t: _default_embed(t, dim=embedding_dim))
        self._generator_fn = generator_fn
        self._entries: dict[str, HyDECorpusEntry] = {}
        self._lock = threading.RLock()

        # Telemetry counters
        self._total_queries = 0
        self._total_hypotheticals_generated = 0
        self._cumulative_bridge_uplift = 0.0
        self._cumulative_latency_ms = 0.0

    def index_document(
        self,
        chunk_id: str,
        text: str,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        vec = self._normalize(self._embed_fn(text))
        entry = HyDECorpusEntry(
            chunk_id=chunk_id,
            text=text,
            parent_id=parent_id,
            metadata=dict(metadata or {}),
            embedding=vec,
        )
        with self._lock:
            self._entries[chunk_id] = entry

    def index_batch(self, items: list[dict[str, Any]]) -> int:
        count = 0
        for item in items:
            self.index_document(
                chunk_id=str(item["chunk_id"]),
                text=str(item["text"]),
                parent_id=item.get("parent_id"),
                metadata=item.get("metadata"),
            )
            count += 1
        return count

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            out = np.zeros_like(arr)
            if out.size > 0:
                out[0] = 1.0
            return out
        return arr / norm

    def _synthesize_deterministic(self, query: str, count: int) -> list[str]:
        tokens = [
            t for t in re.findall(r"[a-z0-9_]+", query.lower()) if t not in _STOPWORDS
        ]
        core_terms = tokens if tokens else ["system", "architecture", "retrieval"]
        core_phrase = " ".join(core_terms)

        expanded_terms: list[str] = []
        for tok in core_terms:
            for key, synonyms in _DOMAIN_EXPANSIONS.items():
                if key in tok or tok in key:
                    expanded_terms.extend(synonyms)

        dedup_expanded = list(dict.fromkeys(expanded_terms))
        bridge_vocab = " ".join(dedup_expanded[:8]) if dedup_expanded else core_phrase

        templates = [
            f"In production architecture, {core_phrase} operates through {bridge_vocab} to guarantee deterministic low-latency execution.",
            f"Technical specification for {core_phrase}: system components coordinate {bridge_vocab} with bounded memory and thread-safe state.",
            f"Operational analysis demonstrates that {core_phrase} improves retrieval precision and resilience across {bridge_vocab} pipelines.",
            f"Implementation details of {core_phrase} leverage {bridge_vocab} metrics and validated invariants.",
        ]
        return [templates[i % len(templates)] for i in range(count)]

    async def synthesize_hypothetical_passages(
        self, query: str, num_hypotheticals: int | None = None
    ) -> list[str]:
        k = max(1, num_hypotheticals or self.num_hypotheticals)
        if self._generator_fn is not None:
            res = self._generator_fn(query, k)
            if isinstance(res, Awaitable):
                passages = await res
            else:
                passages = res
            cleaned = [p.strip() for p in passages if p and p.strip()]
            if cleaned:
                return cleaned[:k]
        return self._synthesize_deterministic(query, k)

    async def retrieve(
        self,
        query: str,
        top_k: int = 3,
        num_hypotheticals: int | None = None,
        hyde_weight: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        weight = self.hyde_weight if hyde_weight is None else float(hyde_weight)
        weight = max(0.0, min(1.0, weight))

        hypotheticals = await self.synthesize_hypothetical_passages(
            query, num_hypotheticals=num_hypotheticals
        )
        raw_query_vec = self._normalize(self._embed_fn(query))
        hyp_vecs = [self._normalize(self._embed_fn(p)) for p in hypotheticals]
        centroid_vec = self._normalize(np.mean(np.stack(hyp_vecs, axis=0), axis=0))

        bridge_vec = self._normalize(
            weight * centroid_vec + (1.0 - weight) * raw_query_vec
        )

        with self._lock:
            entries_snapshot = list(self._entries.values())

        scored: list[dict[str, Any]] = []
        raw_top_score = 0.0
        bridge_top_score = 0.0

        for entry in entries_snapshot:
            assert entry.embedding is not None
            raw_sim = float(np.dot(raw_query_vec, entry.embedding))
            hyde_sim = float(np.dot(centroid_vec, entry.embedding))
            blended_sim = float(np.dot(bridge_vec, entry.embedding))

            raw_top_score = max(raw_top_score, raw_sim)
            bridge_top_score = max(bridge_top_score, blended_sim)

            scored.append(
                {
                    "chunk_id": entry.chunk_id,
                    "parent_id": entry.parent_id,
                    "text": entry.text,
                    "blended_score": round(blended_sim, 4),
                    "hyde_centroid_score": round(hyde_sim, 4),
                    "raw_query_score": round(raw_sim, 4),
                    "metadata": entry.metadata,
                }
            )

        scored.sort(key=lambda x: x["blended_score"], reverse=True)
        top_results = scored[: max(1, top_k)]
        uplift = round(bridge_top_score - raw_top_score, 4)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self._total_queries += 1
            self._total_hypotheticals_generated += len(hypotheticals)
            self._cumulative_bridge_uplift += uplift
            self._cumulative_latency_ms += elapsed_ms

        return {
            "query": query,
            "hyde_weight": weight,
            "hypothetical_passages": hypotheticals,
            "bridge_uplift": uplift,
            "latency_ms": round(elapsed_ms, 3),
            "results": top_results,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_uplift = (
                self._cumulative_bridge_uplift / self._total_queries
                if self._total_queries > 0
                else 0.0
            )
            avg_latency = (
                self._cumulative_latency_ms / self._total_queries
                if self._total_queries > 0
                else 0.0
            )
            return {
                "indexed_chunks": len(self._entries),
                "embedding_dim": self.embedding_dim,
                "default_num_hypotheticals": self.num_hypotheticals,
                "default_hyde_weight": self.hyde_weight,
                "total_queries": self._total_queries,
                "total_hypotheticals_generated": self._total_hypotheticals_generated,
                "avg_bridge_uplift": round(avg_uplift, 4),
                "avg_latency_ms": round(avg_latency, 3),
            }
