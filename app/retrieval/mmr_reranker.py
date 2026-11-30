"""
Phase 48: Maximal Marginal Relevance (MMR) Diversity Reranking & Context Redundancy Suppression.
Balances query relevance against inter-chunk cosine similarity penalty lambda so retrieved
context windows maximize distinct information coverage.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _default_embed_text(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic L2-normalized hashed n-gram embedding for lexical & semantic overlap."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if not tokens:
        return vec

    features = list(tokens)
    if len(tokens) >= 2:
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec


@dataclass(slots=True)
class MMRSelectedChunk:
    chunk_id: str
    text: str
    base_score: float
    query_similarity: float
    max_redundancy_penalty: float
    mmr_score: float
    selection_rank: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "base_score": round(self.base_score, 4),
            "query_similarity": round(self.query_similarity, 4),
            "max_redundancy_penalty": round(self.max_redundancy_penalty, 4),
            "mmr_score": round(self.mmr_score, 4),
            "selection_rank": self.selection_rank,
            "metadata": dict(self.metadata),
        }


class MMRDiversityReranker:
    """
    Maximal Marginal Relevance (MMR) greedy diversity selector:
        MMR(d_i) = lambda * Sim(d_i, q) - (1 - lambda) * max_{d_j in S} Sim(d_i, d_j)
    """

    def __init__(
        self,
        default_lambda: float = 0.65,
        redundancy_alert_threshold: float = 0.80,
        embed_fn: Callable[[str], Sequence[float] | np.ndarray] | None = None,
    ) -> None:
        if not (0.0 <= default_lambda <= 1.0):
            raise ValueError("default_lambda must be between 0.0 and 1.0")
        self.default_lambda = float(default_lambda)
        self.redundancy_alert_threshold = float(redundancy_alert_threshold)
        self._embed_fn = embed_fn or _default_embed_text

        self._lock = threading.RLock()
        self._total_requests = 0
        self._total_candidates_evaluated = 0
        self._total_selected = 0
        self._suppressed_redundant_candidates = 0
        self._cumulative_diversity_gain = 0.0
        self._total_latency_ms = 0.0

    def _encode(self, text: str) -> np.ndarray:
        arr = np.asarray(self._embed_fn(text), dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr

    @staticmethod
    def _mean_pairwise_similarity(vectors: list[np.ndarray]) -> float:
        m = len(vectors)
        if m < 2:
            return 0.0
        mat = np.vstack(vectors)
        sim_matrix = mat @ mat.T
        upper_sum = float(np.sum(np.triu(sim_matrix, k=1)))
        pairs = m * (m - 1) / 2.0
        return upper_sum / pairs

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 4,
        lambda_mult: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        lam = self.default_lambda if lambda_mult is None else float(lambda_mult)
        if not (0.0 <= lam <= 1.0):
            raise ValueError("lambda_mult must be between 0.0 and 1.0")

        if not candidates or top_k <= 0:
            return {
                "query": query,
                "lambda_mult": lam,
                "candidate_count": len(candidates),
                "selected_count": 0,
                "avg_pairwise_similarity_before": 0.0,
                "avg_pairwise_similarity_after": 0.0,
                "diversity_gain": 0.0,
                "suppressed_redundant_count": 0,
                "results": [],
            }

        limit = min(int(top_k), len(candidates))
        q_vec = self._encode(query)

        doc_vecs: list[np.ndarray] = []
        q_sims: list[float] = []
        base_scores: list[float] = []

        for idx, cand in enumerate(candidates):
            text = str(cand.get("text", ""))
            d_vec = self._encode(text)
            doc_vecs.append(d_vec)

            cosine_q = (
                float(np.dot(q_vec, d_vec)) if q_vec.shape == d_vec.shape else 0.0
            )
            raw_score = float(cand.get("score", cand.get("similarity_score", cosine_q)))
            base_scores.append(raw_score)
            # Blend normalized cosine query alignment with upstream retrieval score
            blended_rel = 0.7 * max(0.0, cosine_q) + 0.3 * max(0.0, min(1.0, raw_score))
            q_sims.append(blended_rel)

        # Pairwise cosine similarity matrix across all candidate chunks
        mat = np.vstack(doc_vecs)
        pair_sim = mat @ mat.T

        # Baseline top-k without diversity penalty (pure relevance ordering)
        baseline_indices = sorted(
            range(len(candidates)),
            key=lambda i: (q_sims[i], base_scores[i]),
            reverse=True,
        )[:limit]
        avg_sim_before = self._mean_pairwise_similarity(
            [doc_vecs[i] for i in baseline_indices]
        )

        selected_indices: list[int] = []
        unselected = set(range(len(candidates)))
        selected_records: list[MMRSelectedChunk] = []

        for rank in range(1, limit + 1):
            best_idx = -1
            best_mmr = -math.inf
            best_redundancy = 0.0

            for idx in sorted(unselected):
                if not selected_indices:
                    max_sim_selected = 0.0
                else:
                    max_sim_selected = max(
                        float(pair_sim[idx, s_idx]) for s_idx in selected_indices
                    )

                mmr_val = lam * q_sims[idx] - (1.0 - lam) * max_sim_selected
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = idx
                    best_redundancy = max_sim_selected

            unselected.remove(best_idx)
            selected_indices.append(best_idx)
            cand = candidates[best_idx]
            selected_records.append(
                MMRSelectedChunk(
                    chunk_id=str(cand.get("chunk_id", f"chunk_{best_idx}")),
                    text=str(cand.get("text", "")),
                    base_score=base_scores[best_idx],
                    query_similarity=q_sims[best_idx],
                    max_redundancy_penalty=best_redundancy,
                    mmr_score=best_mmr,
                    selection_rank=rank,
                    metadata=dict(cand.get("metadata", {})),
                )
            )

        avg_sim_after = self._mean_pairwise_similarity(
            [doc_vecs[i] for i in selected_indices]
        )
        diversity_gain = round(max(0.0, avg_sim_before - avg_sim_after), 4)

        suppressed_count = 0
        for idx in unselected:
            if selected_indices:
                max_sim_to_chosen = max(
                    float(pair_sim[idx, s_idx]) for s_idx in selected_indices
                )
                if max_sim_to_chosen >= self.redundancy_alert_threshold:
                    suppressed_count += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._total_requests += 1
            self._total_candidates_evaluated += len(candidates)
            self._total_selected += len(selected_records)
            self._suppressed_redundant_candidates += suppressed_count
            self._cumulative_diversity_gain += diversity_gain
            self._total_latency_ms += elapsed_ms

        return {
            "query": query,
            "lambda_mult": lam,
            "candidate_count": len(candidates),
            "selected_count": len(selected_records),
            "avg_pairwise_similarity_before": round(avg_sim_before, 4),
            "avg_pairwise_similarity_after": round(avg_sim_after, 4),
            "diversity_gain": diversity_gain,
            "suppressed_redundant_count": suppressed_count,
            "results": [rec.to_dict() for rec in selected_records],
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_gain = (
                self._cumulative_diversity_gain / self._total_requests
                if self._total_requests > 0
                else 0.0
            )
            avg_latency = (
                self._total_latency_ms / self._total_requests
                if self._total_requests > 0
                else 0.0
            )
            return {
                "default_lambda": self.default_lambda,
                "redundancy_alert_threshold": self.redundancy_alert_threshold,
                "total_requests": self._total_requests,
                "total_candidates_evaluated": self._total_candidates_evaluated,
                "total_selected": self._total_selected,
                "suppressed_redundant_candidates": self._suppressed_redundant_candidates,
                "avg_diversity_gain": round(avg_gain, 4),
                "avg_latency_ms": round(avg_latency, 4),
            }
