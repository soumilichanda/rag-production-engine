"""
app/core/adaptive_semantic_cache.py
Phase 58: Adaptive Semantic Cache Warming, Query Intent Clustering & TTL Eviction Engine.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np


def _default_embed(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic L2-normalized subword + token hashed embedding vector."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        features = [tok]
        if len(tok) >= 4:
            features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


class AdaptiveSemanticCacheEngine:
    """
    Tenant-isolated semantic cache with online intent centroid clustering,
    proactive cluster pre-warming, and hit-reinforced adaptive TTL eviction.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.88,
        cluster_threshold: float = 0.78,
        base_ttl_seconds: float = 300.0,
        max_ttl_seconds: float = 3600.0,
        max_entries_per_tenant: int = 256,
        embed_fn: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.cluster_threshold = cluster_threshold
        self.base_ttl_seconds = base_ttl_seconds
        self.max_ttl_seconds = max_ttl_seconds
        self.max_entries_per_tenant = max_entries_per_tenant
        self._embed_fn = embed_fn or _default_embed

        self._lock = threading.RLock()
        self._entries: dict[str, OrderedDict[str, dict[str, Any]]] = {}
        self._clusters: dict[str, list[dict[str, Any]]] = {}

        self._hits = 0
        self._misses = 0
        self._evictions_ttl = 0
        self._evictions_lru = 0
        self._warmed_total = 0

    def _compute_adaptive_ttl(self, hit_count: int, base_ttl: float) -> float:
        boost = 1.0 + 0.35 * math.log1p(max(0, hit_count))
        return min(self.max_ttl_seconds, base_ttl * boost)

    def _evict_expired_locked(self, tenant_id: str, now: float) -> int:
        bucket = self._entries.get(tenant_id)
        if not bucket:
            return 0
        expired_keys = [k for k, item in bucket.items() if now >= item["expires_at"]]
        for k in expired_keys:
            del bucket[k]
            self._evictions_ttl += 1
        return len(expired_keys)

    def _assign_intent_cluster_locked(
        self, tenant_id: str, query: str, q_vec: np.ndarray, now: float
    ) -> str:
        tenant_clusters = self._clusters.setdefault(tenant_id, [])
        best_cluster: dict[str, Any] | None = None
        best_sim = -1.0

        for cluster in tenant_clusters:
            sim = float(np.dot(q_vec, cluster["centroid"]))
            if sim > best_sim:
                best_sim = sim
                best_cluster = cluster

        if best_cluster is not None and best_sim >= self.cluster_threshold:
            count = best_cluster["query_count"]
            updated = (best_cluster["centroid"] * count + q_vec) / (count + 1)
            norm = float(np.linalg.norm(updated))
            if norm > 0.0:
                best_cluster["centroid"] = updated / norm
            best_cluster["query_count"] = count + 1
            best_cluster["last_seen"] = now
            return str(best_cluster["cluster_id"])

        cluster_id = f"intent_{len(tenant_clusters) + 1}"
        tenant_clusters.append(
            {
                "cluster_id": cluster_id,
                "canonical_query": query,
                "centroid": q_vec.copy(),
                "query_count": 1,
                "last_seen": now,
                "warmed": False,
            }
        )
        return cluster_id

    def lookup(
        self,
        tenant_id: str,
        query: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else now
        clean_q = query.strip()
        q_vec = self._embed_fn(clean_q)

        with self._lock:
            self._evict_expired_locked(tenant_id, ts)
            cluster_id = self._assign_intent_cluster_locked(
                tenant_id, clean_q, q_vec, ts
            )

            bucket = self._entries.get(tenant_id)
            if not bucket:
                self._misses += 1
                return {
                    "hit": False,
                    "tenant_id": tenant_id,
                    "cluster_id": cluster_id,
                    "similarity": 0.0,
                }

            best_key: str | None = None
            best_sim = -1.0
            for key, item in bucket.items():
                sim = float(np.dot(q_vec, item["embedding"]))
                if sim > best_sim:
                    best_sim = sim
                    best_key = key

            if best_key is not None and best_sim >= self.similarity_threshold:
                entry = bucket[best_key]
                entry["hits"] += 1
                adaptive_ttl = self._compute_adaptive_ttl(
                    entry["hits"], entry["base_ttl"]
                )
                entry["expires_at"] = ts + adaptive_ttl
                bucket.move_to_end(best_key)
                self._hits += 1
                return {
                    "hit": True,
                    "tenant_id": tenant_id,
                    "cluster_id": entry["cluster_id"],
                    "matched_query": entry["query"],
                    "similarity": round(best_sim, 4),
                    "entry_hits": entry["hits"],
                    "ttl_remaining_s": round(entry["expires_at"] - ts, 2),
                    "payload": entry["payload"],
                }

            self._misses += 1
            return {
                "hit": False,
                "tenant_id": tenant_id,
                "cluster_id": cluster_id,
                "similarity": round(max(0.0, best_sim), 4),
            }

    def store(
        self,
        tenant_id: str,
        query: str,
        payload: dict[str, Any],
        ttl_seconds: float | None = None,
        warmed: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else now
        clean_q = query.strip()
        norm_key = clean_q.lower()
        q_vec = self._embed_fn(clean_q)
        base_ttl = (
            float(ttl_seconds) if ttl_seconds is not None else self.base_ttl_seconds
        )

        with self._lock:
            self._evict_expired_locked(tenant_id, ts)
            cluster_id = self._assign_intent_cluster_locked(
                tenant_id, clean_q, q_vec, ts
            )
            bucket = self._entries.setdefault(tenant_id, OrderedDict())

            if norm_key in bucket:
                bucket.move_to_end(norm_key)

            bucket[norm_key] = {
                "query": clean_q,
                "embedding": q_vec,
                "payload": dict(payload),
                "cluster_id": cluster_id,
                "base_ttl": base_ttl,
                "expires_at": ts + base_ttl,
                "hits": 0,
                "warmed": warmed,
            }
            if warmed:
                self._warmed_total += 1

            while len(bucket) > self.max_entries_per_tenant:
                bucket.popitem(last=False)
                self._evictions_lru += 1

            return {
                "stored": True,
                "tenant_id": tenant_id,
                "cluster_id": cluster_id,
                "ttl_seconds": base_ttl,
                "warmed": warmed,
            }

    def warm_intent_clusters(
        self,
        tenant_id: str,
        resolver_fn: Callable[[str], dict[str, Any]],
        top_n_clusters: int = 5,
        min_cluster_queries: int = 1,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else now
        with self._lock:
            clusters = list(self._clusters.get(tenant_id, []))

        eligible = [c for c in clusters if c["query_count"] >= min_cluster_queries]
        eligible.sort(key=lambda c: c["query_count"], reverse=True)
        selected = eligible[:top_n_clusters]

        warmed_items: list[dict[str, Any]] = []
        for cluster in selected:
            canonical_q = str(cluster["canonical_query"])
            payload = resolver_fn(canonical_q)
            self.store(
                tenant_id=tenant_id,
                query=canonical_q,
                payload=payload,
                warmed=True,
                now=ts,
            )
            with self._lock:
                cluster["warmed"] = True
            warmed_items.append(
                {
                    "cluster_id": cluster["cluster_id"],
                    "canonical_query": canonical_q,
                    "query_count": cluster["query_count"],
                }
            )

        return {
            "tenant_id": tenant_id,
            "warmed_clusters": len(warmed_items),
            "details": warmed_items,
        }

    def evict_expired(
        self, tenant_id: str | None = None, now: float | None = None
    ) -> int:
        ts = time.time() if now is None else now
        with self._lock:
            targets = (
                [tenant_id] if tenant_id is not None else list(self._entries.keys())
            )
            removed = 0
            for tid in targets:
                removed += self._evict_expired_locked(tid, ts)
            return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_ratio = (self._hits / total) if total > 0 else 0.0
            active_entries = sum(len(b) for b in self._entries.values())
            total_clusters = sum(len(c) for c in self._clusters.values())
            return {
                "tenants": len(self._entries),
                "active_entries": active_entries,
                "intent_clusters": total_clusters,
                "hits": self._hits,
                "misses": self._misses,
                "hit_ratio": round(hit_ratio, 4),
                "evictions_ttl": self._evictions_ttl,
                "evictions_lru": self._evictions_lru,
                "warmed_entries_total": self._warmed_total,
            }
