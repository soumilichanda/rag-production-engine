"""
app/core/canary_shadow.py
Phase 54: Canary Index Shadow Testing, A/B Retrieval Comparison & Zero-Downtime Rollback.
"""

from __future__ import annotations

import hashlib
import threading
import time
from copy import deepcopy
from typing import Any

from app.core.production_orchestrator import ProductionRAGOrchestrator

DEFAULT_PROD_CONFIG: dict[str, Any] = {
    "version": "v1.0-prod",
    "top_k": 4,
    "enable_decomposition": True,
    "enable_compression": True,
    "use_mmr": True,
    "mmr_lambda": 0.70,
}


class CanaryShadowTester:
    """Executes side-by-side shadow retrieval experiments with safe promotion and O(1) rollback."""

    def __init__(
        self,
        orchestrator: ProductionRAGOrchestrator | None = None,
        initial_config: dict[str, Any] | None = None,
    ) -> None:
        self.orchestrator = orchestrator or ProductionRAGOrchestrator()
        self._lock = threading.RLock()
        base_cfg = deepcopy(initial_config or DEFAULT_PROD_CONFIG)
        self._active_config: dict[str, Any] = base_cfg
        self._config_history: list[dict[str, Any]] = [deepcopy(base_cfg)]
        self._shadow_config: dict[str, Any] | None = None
        self._shadow_ratio: float = 0.0
        self._comparisons: list[dict[str, Any]] = []
        self._total_requests: int = 0
        self._shadowed_requests: int = 0
        self._promotions: int = 0
        self._rollbacks: int = 0

    def configure_canary(
        self,
        shadow_config: dict[str, Any],
        shadow_traffic_ratio: float = 1.0,
    ) -> dict[str, Any]:
        if not (0.0 <= shadow_traffic_ratio <= 1.0):
            raise ValueError("shadow_traffic_ratio must be between 0.0 and 1.0")
        with self._lock:
            merged = deepcopy(self._active_config)
            merged.update(shadow_config)
            merged.setdefault("version", f"v{len(self._config_history) + 1}.0-canary")
            self._shadow_config = merged
            self._shadow_ratio = float(shadow_traffic_ratio)
            self._comparisons.clear()
            return {
                "status": "canary_configured",
                "active_config": deepcopy(self._active_config),
                "shadow_config": deepcopy(self._shadow_config),
                "shadow_traffic_ratio": self._shadow_ratio,
            }

    def _should_shadow(self, query: str) -> bool:
        if self._shadow_config is None or self._shadow_ratio <= 0.0:
            return False
        if self._shadow_ratio >= 1.0:
            return True
        digest = hashlib.sha256(query.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") / float(2**32)
        return bucket < self._shadow_ratio

    def _run_with_config(
        self, query: str, cfg: dict[str, Any]
    ) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        outcome = self.orchestrator.execute(
            query=query,
            top_k=int(cfg.get("top_k", 4)),
            enable_decomposition=bool(cfg.get("enable_decomposition", True)),
            enable_compression=bool(cfg.get("enable_compression", True)),
            use_mmr=bool(cfg.get("use_mmr", True)),
            mmr_lambda=float(cfg.get("mmr_lambda", 0.70)),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return outcome, latency_ms

    @staticmethod
    def _extract_chunk_ids(outcome: dict[str, Any]) -> list[str]:
        chunks = (
            outcome.get("citations")
            or outcome.get("retrieved_chunks")
            or outcome.get("results")
            or []
        )
        ids: list[str] = []
        for item in chunks:
            if isinstance(item, dict) and "chunk_id" in item:
                ids.append(str(item["chunk_id"]))
            elif isinstance(item, str):
                ids.append(item)
        return ids

    def evaluate_shadow_query(
        self, query: str, force_shadow: bool = False
    ) -> dict[str, Any]:
        with self._lock:
            self._total_requests += 1
            prod_cfg = deepcopy(self._active_config)
            shadow_cfg = (
                deepcopy(self._shadow_config)
                if (force_shadow or self._should_shadow(query))
                else None
            )

        prod_out, prod_ms = self._run_with_config(query, prod_cfg)
        if shadow_cfg is None:
            return {
                "shadow_executed": False,
                "active_version": prod_cfg.get("version"),
                "prod_latency_ms": round(prod_ms, 3),
                "result": prod_out,
            }

        shadow_out, shadow_ms = self._run_with_config(query, shadow_cfg)
        prod_ids = self._extract_chunk_ids(prod_out)
        shadow_ids = self._extract_chunk_ids(shadow_out)

        prod_set, shadow_set = set(prod_ids), set(shadow_ids)
        union_len = len(prod_set | shadow_set)
        jaccard = (len(prod_set & shadow_set) / union_len) if union_len > 0 else 1.0
        top1_agree = prod_ids[:1] == shadow_ids[:1]

        prod_fid = float(prod_out.get("faithfulness_score", 1.0))
        shadow_fid = float(shadow_out.get("faithfulness_score", 1.0))
        fidelity_delta = round(shadow_fid - prod_fid, 4)
        latency_delta_ms = round(shadow_ms - prod_ms, 3)

        comparison = {
            "query": query,
            "jaccard_overlap": round(jaccard, 4),
            "top1_agreement": top1_agree,
            "prod_faithfulness": round(prod_fid, 4),
            "shadow_faithfulness": round(shadow_fid, 4),
            "faithfulness_delta": fidelity_delta,
            "prod_latency_ms": round(prod_ms, 3),
            "shadow_latency_ms": round(shadow_ms, 3),
            "latency_delta_ms": latency_delta_ms,
        }

        with self._lock:
            self._shadowed_requests += 1
            self._comparisons.append(comparison)

        return {
            "shadow_executed": True,
            "active_version": prod_cfg.get("version"),
            "shadow_version": shadow_cfg.get("version"),
            "comparison": comparison,
            "result": prod_out,
        }

    def promote_canary(
        self,
        min_samples: int = 1,
        max_fidelity_drop: float = 0.05,
        force: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._shadow_config is None:
                raise ValueError("No active canary shadow configuration to promote")
            sample_count = len(self._comparisons)
            if not force and sample_count < min_samples:
                raise ValueError(
                    f"Insufficient shadow samples ({sample_count} < {min_samples})"
                )

            avg_delta = (
                sum(c["faithfulness_delta"] for c in self._comparisons) / sample_count
                if sample_count > 0
                else 0.0
            )
            if not force and avg_delta < -abs(max_fidelity_drop):
                raise ValueError(
                    f"Promotion blocked by fidelity gate: avg delta {avg_delta:.4f} < -{abs(max_fidelity_drop):.4f}"
                )

            promoted = deepcopy(self._shadow_config)
            self._active_config = promoted
            self._config_history.append(deepcopy(promoted))
            self._shadow_config = None
            self._shadow_ratio = 0.0
            self._promotions += 1
            return {
                "status": "promoted",
                "active_config": deepcopy(self._active_config),
                "samples_evaluated": sample_count,
                "avg_faithfulness_delta": round(avg_delta, 4),
                "history_depth": len(self._config_history),
            }

    def rollback(self, target_version: str | None = None) -> dict[str, Any]:
        with self._lock:
            if len(self._config_history) < 2 and target_version is None:
                raise ValueError(
                    "No prior configuration revision available for rollback"
                )

            if target_version is not None:
                matches = [
                    c
                    for c in self._config_history
                    if c.get("version") == target_version
                ]
                if not matches:
                    raise ValueError(
                        f"Target version '{target_version}' not found in configuration history"
                    )
                restored = deepcopy(matches[-1])
            else:
                self._config_history.pop()
                restored = deepcopy(self._config_history[-1])

            self._active_config = restored
            self._shadow_config = None
            self._shadow_ratio = 0.0
            self._rollbacks += 1
            return {
                "status": "rolled_back",
                "active_config": deepcopy(self._active_config),
                "rollbacks_total": self._rollbacks,
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._comparisons)
            avg_jaccard = (
                sum(c["jaccard_overlap"] for c in self._comparisons) / n
                if n > 0
                else 0.0
            )
            avg_fid_delta = (
                sum(c["faithfulness_delta"] for c in self._comparisons) / n
                if n > 0
                else 0.0
            )
            avg_lat_delta = (
                sum(c["latency_delta_ms"] for c in self._comparisons) / n
                if n > 0
                else 0.0
            )
            return {
                "active_config": deepcopy(self._active_config),
                "shadow_config": deepcopy(self._shadow_config),
                "shadow_traffic_ratio": self._shadow_ratio,
                "total_requests": self._total_requests,
                "shadowed_requests": self._shadowed_requests,
                "samples_in_window": n,
                "avg_jaccard_overlap": round(avg_jaccard, 4),
                "avg_faithfulness_delta": round(avg_fid_delta, 4),
                "avg_latency_delta_ms": round(avg_lat_delta, 3),
                "promotions_total": self._promotions,
                "rollbacks_total": self._rollbacks,
                "history_versions": [c.get("version") for c in self._config_history],
            }
