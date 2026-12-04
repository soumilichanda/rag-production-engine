"""
app/core/semantic_router.py
Phase 52: Multi-Tenant Semantic Query Router, Adaptive Cache Warmer & Load Benchmarker.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from app.core.production_orchestrator import ProductionRAGOrchestrator


def _embed_text(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic L2-normalized token-hashed embedding vector."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


ROUTE_PROFILES: dict[str, dict[str, Any]] = {
    "exact_identifier": {
        "description": "Lexical-heavy lookup for error codes, endpoints, SKUs, and identifiers",
        "enable_decomposition": False,
        "enable_compression": False,
        "use_mmr": False,
        "mmr_lambda": 0.85,
        "top_k": 3,
        "exemplars": [
            "HTTP 429 error code endpoint /v1/rag/query",
            "SHA-256 checksum frame identifier token_id",
        ],
    },
    "analytical_multihop": {
        "description": "Multi-clause comparison and architectural synthesis with decomposition and MMR",
        "enable_decomposition": True,
        "enable_compression": True,
        "use_mmr": True,
        "mmr_lambda": 0.65,
        "top_k": 5,
        "exemplars": [
            "Compare Reciprocal Rank Fusion vs HyDE retrieval and explain trade-offs",
            "How does WAL rotation interact with snapshot compaction and recovery?",
        ],
    },
    "compliance_sensitive": {
        "description": "Strict guardrail and PII-scrubbed retrieval for regulated tenant workloads",
        "enable_decomposition": False,
        "enable_compression": True,
        "use_mmr": True,
        "mmr_lambda": 0.75,
        "top_k": 4,
        "exemplars": [
            "SSN email secret credential audit compliance policy redaction",
            "PII customer personal data governance and safety filtering",
        ],
    },
    "factual_lookup": {
        "description": "Low-latency single-hop factual retrieval optimized for semantic cache hits",
        "enable_decomposition": False,
        "enable_compression": False,
        "use_mmr": False,
        "mmr_lambda": 0.80,
        "top_k": 3,
        "exemplars": [
            "What is the default cosine similarity threshold?",
            "How does HNSW indexing accelerate vector search?",
        ],
    },
}


class AdaptiveCacheWarmer:
    """Tenant-isolated semantic cache with frequency tracking and proactive warmup."""

    def __init__(
        self,
        max_entries_per_tenant: int = 256,
        similarity_threshold: float = 0.92,
        warmup_min_hits: int = 2,
    ) -> None:
        self.max_entries_per_tenant = max_entries_per_tenant
        self.similarity_threshold = similarity_threshold
        self.warmup_min_hits = warmup_min_hits
        self._lock = threading.RLock()
        self._caches: dict[
            str, OrderedDict[str, tuple[np.ndarray, dict[str, Any]]]
        ] = {}
        self._query_counts: dict[str, dict[str, int]] = {}
        self._hits = 0
        self._misses = 0
        self._warmed_count = 0

    def lookup(self, tenant_id: str, query: str) -> dict[str, Any] | None:
        norm_q = query.strip().lower()
        q_vec = _embed_text(norm_q)
        with self._lock:
            counts = self._query_counts.setdefault(tenant_id, {})
            counts[norm_q] = counts.get(norm_q, 0) + 1

            tenant_cache = self._caches.get(tenant_id)
            if not tenant_cache:
                self._misses += 1
                return None

            best_key: str | None = None
            best_sim = -1.0
            for key, (vec, _) in tenant_cache.items():
                sim = float(np.dot(q_vec, vec))
                if sim > best_sim:
                    best_sim = sim
                    best_key = key

            if best_key is not None and best_sim >= self.similarity_threshold:
                self._hits += 1
                tenant_cache.move_to_end(best_key)
                _, cached_payload = tenant_cache[best_key]
                return {**cached_payload, "cache_similarity": round(best_sim, 4)}

            self._misses += 1
            return None

    def store(
        self, tenant_id: str, query: str, response: dict[str, Any], warmed: bool = False
    ) -> None:
        norm_q = query.strip().lower()
        q_vec = _embed_text(norm_q)
        with self._lock:
            tenant_cache = self._caches.setdefault(tenant_id, OrderedDict())
            if norm_q in tenant_cache:
                tenant_cache.move_to_end(norm_q)
            tenant_cache[norm_q] = (q_vec, dict(response))
            if warmed:
                self._warmed_count += 1
            while len(tenant_cache) > self.max_entries_per_tenant:
                tenant_cache.popitem(last=False)

    def warm_queries(
        self,
        tenant_id: str,
        queries: list[str],
        orchestrator: ProductionRAGOrchestrator,
    ) -> dict[str, Any]:
        warmed_queries: list[str] = []
        for q in queries:
            clean_q = q.strip()
            if not clean_q:
                continue
            outcome = orchestrator.execute(query=clean_q, top_k=3)
            if not outcome.get("blocked"):
                self.store(
                    tenant_id=tenant_id, query=clean_q, response=outcome, warmed=True
                )
                warmed_queries.append(clean_q)
        return {
            "tenant_id": tenant_id,
            "warmed_count": len(warmed_queries),
            "warmed_queries": warmed_queries,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            active_entries = sum(len(c) for c in self._caches.values())
            return {
                "tenants_tracked": len(self._caches),
                "active_entries": active_entries,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(hit_rate, 4),
                "warmed_entries_total": self._warmed_count,
            }


class SemanticPipelineRouter:
    """Routes multi-tenant queries to specialized RAG execution profiles with adaptive caching."""

    def __init__(
        self,
        orchestrator: ProductionRAGOrchestrator | None = None,
        cache_warmer: AdaptiveCacheWarmer | None = None,
    ) -> None:
        self.orchestrator = orchestrator or ProductionRAGOrchestrator()
        self.cache_warmer = cache_warmer or AdaptiveCacheWarmer()
        self._lock = threading.RLock()
        self._route_counts: dict[str, int] = {k: 0 for k in ROUTE_PROFILES}
        self._total_routed = 0
        self._centroids: dict[str, np.ndarray] = {}
        for name, cfg in ROUTE_PROFILES.items():
            vecs = [_embed_text(ex) for ex in cfg["exemplars"]]
            centroid = np.mean(np.vstack(vecs), axis=0)
            norm = float(np.linalg.norm(centroid))
            self._centroids[name] = centroid / norm if norm > 0.0 else centroid

    def classify_intent(self, query: str) -> tuple[str, float, dict[str, float]]:
        q_lower = query.lower()
        q_vec = _embed_text(query)
        scores: dict[str, float] = {}
        for name, centroid in self._centroids.items():
            scores[name] = round(float(np.dot(q_vec, centroid)), 4)

        if any(
            tok in q_lower
            for tok in ("ssn", "pii", "secret", "password", "compliance", "redact")
        ):
            scores["compliance_sensitive"] = round(
                scores["compliance_sensitive"] + 0.35, 4
            )
        if any(
            tok in q_lower
            for tok in (
                " vs ",
                "versus",
                "compare",
                "trade-off",
                "interact",
                " and how ",
            )
        ):
            scores["analytical_multihop"] = round(
                scores["analytical_multihop"] + 0.30, 4
            )
        if re.search(r"(/v1/|http\s*\d{3}|sha-?256|lc\s*\d+|_[a-z]+)", q_lower):
            scores["exact_identifier"] = round(scores["exact_identifier"] + 0.30, 4)

        selected = max(scores.items(), key=lambda item: item[1])[0]
        return selected, scores[selected], scores

    def route_and_execute(
        self,
        query: str,
        tenant_id: str = "default",
        use_cache: bool = True,
        override_profile: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if override_profile and override_profile in ROUTE_PROFILES:
            profile_name = override_profile
            confidence = 1.0
            scores = {override_profile: 1.0}
        else:
            profile_name, confidence, scores = self.classify_intent(query)

        profile = ROUTE_PROFILES[profile_name]

        with self._lock:
            self._total_routed += 1
            self._route_counts[profile_name] = (
                self._route_counts.get(profile_name, 0) + 1
            )

        if use_cache:
            cached = self.cache_warmer.lookup(tenant_id=tenant_id, query=query)
            if cached is not None:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "tenant_id": tenant_id,
                    "routed_profile": profile_name,
                    "routing_confidence": confidence,
                    "profile_scores": scores,
                    "cache_hit": True,
                    "latency_ms": round(latency_ms, 3),
                    "result": cached,
                }

        outcome = self.orchestrator.execute(
            query=query,
            top_k=int(profile["top_k"]),
            enable_decomposition=bool(profile["enable_decomposition"]),
            enable_compression=bool(profile["enable_compression"]),
            use_mmr=bool(profile["use_mmr"]),
            mmr_lambda=float(profile["mmr_lambda"]),
        )
        if use_cache and not outcome.get("blocked"):
            self.cache_warmer.store(tenant_id=tenant_id, query=query, response=outcome)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tenant_id": tenant_id,
            "routed_profile": profile_name,
            "routing_confidence": confidence,
            "profile_scores": scores,
            "cache_hit": False,
            "latency_ms": round(latency_ms, 3),
            "result": outcome,
        }

    def run_load_benchmark(
        self,
        queries: list[str],
        iterations: int = 20,
        tenant_id: str = "benchmark-tenant",
        warm_cache_first: bool = True,
    ) -> dict[str, Any]:
        if not queries:
            raise ValueError("queries must not be empty")
        if iterations < 1 or iterations > 500:
            raise ValueError("iterations must be between 1 and 500")

        if warm_cache_first:
            self.cache_warmer.warm_queries(
                tenant_id=tenant_id,
                queries=list(dict.fromkeys(queries)),
                orchestrator=self.orchestrator,
            )

        latencies: list[float] = []
        cache_hits = 0
        wall_start = time.perf_counter()
        for i in range(iterations):
            q = queries[i % len(queries)]
            res = self.route_and_execute(query=q, tenant_id=tenant_id, use_cache=True)
            latencies.append(float(res["latency_ms"]))
            if res["cache_hit"]:
                cache_hits += 1
        wall_elapsed_s = max(time.perf_counter() - wall_start, 1e-6)

        sorted_lat = sorted(latencies)

        def _pct(p: float) -> float:
            idx = min(
                len(sorted_lat) - 1,
                max(0, math.ceil((p / 100.0) * len(sorted_lat)) - 1),
            )
            return round(sorted_lat[idx], 3)

        return {
            "tenant_id": tenant_id,
            "total_requests": iterations,
            "unique_queries": len(set(queries)),
            "warm_cache_first": warm_cache_first,
            "cache_hit_ratio": round(cache_hits / iterations, 4),
            "throughput_rps": round(iterations / wall_elapsed_s, 2),
            "latency_ms": {
                "p50": _pct(50.0),
                "p95": _pct(95.0),
                "p99": _pct(99.0),
                "mean": round(sum(sorted_lat) / len(sorted_lat), 3),
            },
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_routed": self._total_routed,
                "route_distribution": dict(self._route_counts),
                "available_profiles": list(ROUTE_PROFILES.keys()),
                "cache": self.cache_warmer.stats(),
            }
