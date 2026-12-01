"""Phase 49: Reciprocal Rank Fusion (RRF) Multi-Retriever Orchestrator & Unified Hybrid Pipeline."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from threading import RLock
from typing import Any


@dataclass
class HybridStageHit:
    """Intermediate ranked candidate produced by a single retrieval stage."""

    chunk_id: str
    text: str
    stage: str
    rank: int
    raw_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HybridPipelineResult:
    """Unified multi-stage fused and optionally diversity-reranked result."""

    chunk_id: str
    text: str
    rrf_score: float
    final_score: float
    contributing_stages: list[str]
    stage_ranks: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridRRFOrchestrator:
    """Unifies Dense, BM25 Lexical, HyDE Bridge, and MMR Diversity stages via RRF."""

    def __init__(
        self,
        rrf_k: int = 60,
        dimension: int = 64,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.rrf_k = rrf_k
        self.dimension = dimension
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self._lock = RLock()
        self._documents: dict[str, dict[str, Any]] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_vectors: dict[str, list[float]] = {}
        self._df: Counter[str] = Counter()

        # Telemetry counters
        self._total_queries = 0
        self._total_fused_candidates = 0
        self._mmr_applied_count = 0
        self._stage_invocations: Counter[str] = Counter()
        self._cumulative_latency_ms = 0.0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def _embed_text(self, text: str) -> list[float]:
        tokens = self._tokenize(text)
        vec = [0.0] * self.dimension
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=False))

    def ingest_documents(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        """Index documents into dense vector and BM25 lexical structures."""
        indexed = 0
        with self._lock:
            for doc in documents:
                chunk_id = str(doc.get("chunk_id", "")).strip()
                text = str(doc.get("text", "")).strip()
                if not chunk_id or not text:
                    continue
                if chunk_id in self._doc_tokens:
                    for term in set(self._doc_tokens[chunk_id]):
                        self._df[term] = max(0, self._df[term] - 1)

                tokens = self._tokenize(text)
                self._documents[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": dict(doc.get("metadata") or {}),
                }
                self._doc_tokens[chunk_id] = tokens
                self._doc_vectors[chunk_id] = self._embed_text(text)
                for term in set(tokens):
                    self._df[term] += 1
                indexed += 1

            return {
                "indexed_count": indexed,
                "corpus_size": len(self._documents),
            }

    def _rank_dense(self, query_vec: list[float], limit: int) -> list[HybridStageHit]:
        scored: list[tuple[float, str]] = []
        for cid, dvec in self._doc_vectors.items():
            sim = self._cosine(query_vec, dvec)
            scored.append((sim, cid))
        scored.sort(key=lambda item: (-item[0], item[1]))
        hits: list[HybridStageHit] = []
        for rank_idx, (score, cid) in enumerate(scored[:limit], start=1):
            doc = self._documents[cid]
            hits.append(
                HybridStageHit(
                    chunk_id=cid,
                    text=doc["text"],
                    stage="dense",
                    rank=rank_idx,
                    raw_score=round(score, 6),
                    metadata=doc["metadata"],
                )
            )
        return hits

    def _rank_bm25(self, query_tokens: list[str], limit: int) -> list[HybridStageHit]:
        n_docs = len(self._documents)
        if n_docs == 0 or not query_tokens:
            return []
        avg_dl = sum(len(t) for t in self._doc_tokens.values()) / max(1, n_docs)
        q_terms = Counter(query_tokens)

        scored: list[tuple[float, str]] = []
        for cid, tokens in self._doc_tokens.items():
            dl = len(tokens)
            tf_map = Counter(tokens)
            score = 0.0
            for term, q_freq in q_terms.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.bm25_k1 * (
                    1.0 - self.bm25_b + self.bm25_b * (dl / max(1.0, avg_dl))
                )
                score += q_freq * idf * ((tf * (self.bm25_k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, cid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        hits: list[HybridStageHit] = []
        for rank_idx, (score, cid) in enumerate(scored[:limit], start=1):
            doc = self._documents[cid]
            hits.append(
                HybridStageHit(
                    chunk_id=cid,
                    text=doc["text"],
                    stage="bm25",
                    rank=rank_idx,
                    raw_score=round(score, 6),
                    metadata=doc["metadata"],
                )
            )
        return hits

    def _synthesize_hyde_passage(self, query: str) -> str:
        clean = query.strip().rstrip("?")
        return (
            f"Technical architecture overview: {clean}. "
            f"In production systems, {clean} is implemented using deterministic indexing, "
            f"low-latency vector retrieval, and verified rank fusion pipelines."
        )

    def _rank_hyde(
        self, query: str, query_vec: list[float], limit: int
    ) -> list[HybridStageHit]:
        hypo_passage = self._synthesize_hyde_passage(query)
        hypo_vec = self._embed_text(hypo_passage)
        blended = [
            0.25 * q + 0.75 * h for q, h in zip(query_vec, hypo_vec, strict=False)
        ]
        norm = math.sqrt(sum(v * v for v in blended))
        if norm > 0.0:
            blended = [v / norm for v in blended]

        scored: list[tuple[float, str]] = []
        for cid, dvec in self._doc_vectors.items():
            sim = self._cosine(blended, dvec)
            scored.append((sim, cid))
        scored.sort(key=lambda item: (-item[0], item[1]))

        hits: list[HybridStageHit] = []
        for rank_idx, (score, cid) in enumerate(scored[:limit], start=1):
            doc = self._documents[cid]
            hits.append(
                HybridStageHit(
                    chunk_id=cid,
                    text=doc["text"],
                    stage="hyde",
                    rank=rank_idx,
                    raw_score=round(score, 6),
                    metadata=doc["metadata"],
                )
            )
        return hits

    def _apply_mmr_diversity(
        self,
        candidates: list[HybridPipelineResult],
        query_vec: list[float],
        top_k: int,
        mmr_lambda: float,
    ) -> list[HybridPipelineResult]:
        if not candidates:
            return []
        max_rrf = max(c.rrf_score for c in candidates) or 1.0
        remaining = list(candidates)
        selected: list[HybridPipelineResult] = []
        selected_vecs: list[list[float]] = []

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_mmr = -1e9
            for idx, cand in enumerate(remaining):
                cvec = self._doc_vectors.get(cand.chunk_id) or self._embed_text(
                    cand.text
                )
                rel = 0.5 * (cand.rrf_score / max_rrf) + 0.5 * max(
                    0.0, self._cosine(query_vec, cvec)
                )
                max_redundancy = (
                    max(self._cosine(cvec, svec) for svec in selected_vecs)
                    if selected_vecs
                    else 0.0
                )
                mmr_score = mmr_lambda * rel - (1.0 - mmr_lambda) * max_redundancy
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx

            chosen = remaining.pop(best_idx)
            chosen_vec = self._doc_vectors.get(chosen.chunk_id) or self._embed_text(
                chosen.text
            )
            chosen.final_score = round(best_mmr, 6)
            selected.append(chosen)
            selected_vecs.append(chosen_vec)

        return selected

    def search(
        self,
        query: str,
        top_k: int = 5,
        enable_dense: bool = True,
        enable_bm25: bool = True,
        enable_hyde: bool = True,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
        stage_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Execute multi-stage RRF fusion with optional MMR diversity reranking."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not (0.0 <= mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda must be between 0.0 and 1.0")
        if not (enable_dense or enable_bm25 or enable_hyde):
            raise ValueError("At least one retrieval stage must be enabled")

        weights = {"dense": 1.0, "bm25": 1.0, "hyde": 0.85}
        if stage_weights:
            weights.update(stage_weights)

        start = time.perf_counter()
        with self._lock:
            candidate_pool = max(top_k * 3, 10)
            query_vec = self._embed_text(clean_query)
            query_tokens = self._tokenize(clean_query)

            stage_lists: dict[str, list[HybridStageHit]] = {}
            if enable_dense:
                stage_lists["dense"] = self._rank_dense(query_vec, candidate_pool)
                self._stage_invocations["dense"] += 1
            if enable_bm25:
                stage_lists["bm25"] = self._rank_bm25(query_tokens, candidate_pool)
                self._stage_invocations["bm25"] += 1
            if enable_hyde:
                stage_lists["hyde"] = self._rank_hyde(
                    clean_query, query_vec, candidate_pool
                )
                self._stage_invocations["hyde"] += 1

            rrf_scores: dict[str, float] = {}
            stage_ranks: dict[str, dict[str, int]] = {}
            doc_lookup: dict[str, HybridStageHit] = {}

            for stage_name, hits in stage_lists.items():
                w = float(weights.get(stage_name, 1.0))
                for hit in hits:
                    rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                        w / (self.rrf_k + hit.rank)
                    )
                    stage_ranks.setdefault(hit.chunk_id, {})[stage_name] = hit.rank
                    doc_lookup.setdefault(hit.chunk_id, hit)

            fused: list[HybridPipelineResult] = []
            for cid, score in rrf_scores.items():
                base_hit = doc_lookup[cid]
                ranks = stage_ranks[cid]
                fused.append(
                    HybridPipelineResult(
                        chunk_id=cid,
                        text=base_hit.text,
                        rrf_score=round(score, 6),
                        final_score=round(score, 6),
                        contributing_stages=sorted(ranks.keys()),
                        stage_ranks=ranks,
                        metadata=base_hit.metadata,
                    )
                )

            fused.sort(
                key=lambda r: (-r.rrf_score, -len(r.contributing_stages), r.chunk_id)
            )

            if use_mmr:
                final_results = self._apply_mmr_diversity(
                    fused[:candidate_pool],
                    query_vec,
                    top_k=top_k,
                    mmr_lambda=mmr_lambda,
                )
                self._mmr_applied_count += 1
            else:
                final_results = fused[:top_k]

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._total_queries += 1
            self._total_fused_candidates += len(fused)
            self._cumulative_latency_ms += elapsed_ms

            return {
                "query": clean_query,
                "rrf_k": self.rrf_k,
                "active_stages": sorted(stage_lists.keys()),
                "mmr_applied": use_mmr,
                "mmr_lambda": mmr_lambda if use_mmr else None,
                "total_candidates_fused": len(fused),
                "latency_ms": round(elapsed_ms, 3),
                "results": [
                    {
                        "chunk_id": r.chunk_id,
                        "text": r.text,
                        "rrf_score": r.rrf_score,
                        "final_score": r.final_score,
                        "contributing_stages": r.contributing_stages,
                        "stage_ranks": r.stage_ranks,
                        "metadata": r.metadata,
                    }
                    for r in final_results
                ],
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                round(self._cumulative_latency_ms / self._total_queries, 3)
                if self._total_queries > 0
                else 0.0
            )
            return {
                "rrf_k": self.rrf_k,
                "corpus_size": len(self._documents),
                "total_queries": self._total_queries,
                "total_fused_candidates": self._total_fused_candidates,
                "mmr_applied_count": self._mmr_applied_count,
                "stage_invocations": dict(self._stage_invocations),
                "avg_latency_ms": avg_latency,
            }
