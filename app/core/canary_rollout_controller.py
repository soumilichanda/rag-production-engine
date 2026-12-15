"""
app/core/canary_rollout_controller.py
Phase 61: Automated Canary Rollout, Shadow Traffic Mirroring & Regression Gate Controller.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

ROLLOUT_STAGES: tuple[int, ...] = (0, 10, 25, 50, 100)


class CanaryRolloutController:
    """Manages progressive canary traffic weights, v1/v2 shadow mirroring, and automated regression gates."""

    def __init__(
        self,
        v1_executor: Callable[[str, str, int], dict[str, Any]] | None = None,
        v2_executor: Callable[[str, str, int], dict[str, Any]] | None = None,
        initial_weight_pct: int = 10,
        min_samples_for_gate: int = 3,
        min_citation_overlap: float = 0.50,
        max_latency_delta_ms: float = 150.0,
        window_size: int = 100,
    ) -> None:
        if not (0 <= initial_weight_pct <= 100):
            raise ValueError("initial_weight_pct must be between 0 and 100")
        self._v1_executor = v1_executor or self._default_v1
        self._v2_executor = v2_executor or self._default_v2
        self._lock = threading.RLock()

        self._canary_weight_pct = int(initial_weight_pct)
        self._min_samples = max(1, int(min_samples_for_gate))
        self._min_overlap = float(min_citation_overlap)
        self._max_latency_delta_ms = float(max_latency_delta_ms)

        self._state = "ACTIVE" if self._canary_weight_pct > 0 else "IDLE"
        self._samples: deque[dict[str, Any]] = deque(maxlen=max(10, int(window_size)))
        self._total_requests = 0
        self._shadowed_requests = 0
        self._canary_served = 0
        self._promotions = 0
        self._rollbacks = 0
        self._last_gate_decision: dict[str, Any] | None = None

    @staticmethod
    def _default_v1(query: str, tenant_id: str, top_k: int) -> dict[str, Any]:
        tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_]+", query)][
            : max(1, top_k)
        ]
        citations = [f"{tenant_id}:v1:{tok}" for tok in tokens]
        return {
            "engine": "v1",
            "answer": f"[v1] Grounded response for: {query}",
            "citations": citations,
        }

    @staticmethod
    def _default_v2(query: str, tenant_id: str, top_k: int) -> dict[str, Any]:
        tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_]+", query)][
            : max(1, top_k)
        ]
        citations = [f"{tenant_id}:v1:{tok}" for tok in tokens]
        return {
            "engine": "v2",
            "answer": f"[v2] Multi-modal response for: {query}",
            "citations": citations,
        }

    @staticmethod
    def _extract_citation_keys(outcome: dict[str, Any]) -> set[str]:
        raw = outcome.get("citations") or outcome.get("retrieved_chunks") or []
        keys: set[str] = set()
        for item in raw:
            if isinstance(item, dict):
                cid = item.get("chunk_id") or item.get("id") or item.get("source")
                if cid is not None:
                    keys.add(str(cid))
            elif item is not None:
                keys.add(str(item))
        return keys

    @staticmethod
    def _token_jaccard(text_a: str, text_b: str) -> float:
        toks_a = set(re.findall(r"[a-zA-Z0-9_]+", text_a.lower()))
        toks_b = set(re.findall(r"[a-zA-Z0-9_]+", text_b.lower()))
        union = toks_a | toks_b
        return (len(toks_a & toks_b) / len(union)) if union else 1.0

    def _bucket_pct(self, routing_key: str) -> int:
        digest = hashlib.sha256(routing_key.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % 100

    def mirror_query(
        self,
        query: str,
        tenant_id: str = "default",
        top_k: int = 4,
        force_shadow: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._total_requests += 1
            weight = self._canary_weight_pct
            bucket = self._bucket_pct(f"{tenant_id}:{query}")
            route_to_canary = bucket < weight
            if route_to_canary:
                self._canary_served += 1

        t_v1 = time.perf_counter()
        v1_out = self._v1_executor(query, tenant_id, top_k)
        v1_ms = (time.perf_counter() - t_v1) * 1000.0

        should_shadow = force_shadow or route_to_canary or weight > 0
        if not should_shadow:
            return {
                "served_track": "v1",
                "shadow_mirrored": False,
                "canary_weight_pct": weight,
                "v1_latency_ms": round(v1_ms, 3),
                "response": v1_out,
            }

        t_v2 = time.perf_counter()
        v2_error: str | None = None
        try:
            v2_out = self._v2_executor(query, tenant_id, top_k)
        except Exception as exc:  # noqa: BLE001
            v2_error = str(exc)
            v2_out = {"answer": "", "citations": [], "error": v2_error}
        v2_ms = (time.perf_counter() - t_v2) * 1000.0

        c1 = self._extract_citation_keys(v1_out)
        c2 = self._extract_citation_keys(v2_out)
        union_c = c1 | c2
        citation_overlap = (len(c1 & c2) / len(union_c)) if union_c else 1.0
        answer_similarity = self._token_jaccard(
            str(v1_out.get("answer", "")),
            str(v2_out.get("answer", "")),
        )
        latency_delta_ms = round(v2_ms - v1_ms, 3)

        sample = {
            "tenant_id": tenant_id,
            "query": query,
            "citation_overlap": round(citation_overlap, 4),
            "answer_similarity": round(answer_similarity, 4),
            "v1_latency_ms": round(v1_ms, 3),
            "v2_latency_ms": round(v2_ms, 3),
            "latency_delta_ms": latency_delta_ms,
            "v2_error": v2_error,
        }

        with self._lock:
            self._shadowed_requests += 1
            self._samples.append(sample)

        served = v2_out if (route_to_canary and v2_error is None) else v1_out
        served_track = "v2" if (route_to_canary and v2_error is None) else "v1"

        return {
            "served_track": served_track,
            "shadow_mirrored": True,
            "canary_weight_pct": weight,
            "comparison": sample,
            "response": served,
        }

    def evaluate_rollout(self, auto_adjust: bool = True) -> dict[str, Any]:
        with self._lock:
            n = len(self._samples)
            if n < self._min_samples:
                decision = {
                    "action": "HOLD",
                    "reason": f"Insufficient shadow samples ({n} < {self._min_samples})",
                    "canary_weight_pct": self._canary_weight_pct,
                    "state": self._state,
                    "samples_evaluated": n,
                }
                self._last_gate_decision = decision
                return decision

            samples_list = list(self._samples)
            error_count = sum(1 for s in samples_list if s["v2_error"] is not None)
            avg_overlap = sum(s["citation_overlap"] for s in samples_list) / n
            avg_similarity = sum(s["answer_similarity"] for s in samples_list) / n
            deltas = sorted(s["latency_delta_ms"] for s in samples_list)
            p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
            p95_delta_ms = deltas[p95_idx]

            regression_reasons: list[str] = []
            if error_count > 0:
                regression_reasons.append(f"v2_errors={error_count}")
            if avg_overlap < self._min_overlap:
                regression_reasons.append(
                    f"avg_citation_overlap={avg_overlap:.4f} < {self._min_overlap:.4f}"
                )
            if p95_delta_ms > self._max_latency_delta_ms:
                regression_reasons.append(
                    f"p95_latency_delta_ms={p95_delta_ms:.2f} > {self._max_latency_delta_ms:.2f}"
                )

            if regression_reasons:
                prev_weight = self._canary_weight_pct
                if auto_adjust:
                    self._canary_weight_pct = 0
                    self._state = "ROLLED_BACK"
                    self._rollbacks += 1
                decision = {
                    "action": "ROLLBACK",
                    "reasons": regression_reasons,
                    "previous_weight_pct": prev_weight,
                    "canary_weight_pct": self._canary_weight_pct,
                    "state": self._state,
                    "metrics": {
                        "samples": n,
                        "avg_citation_overlap": round(avg_overlap, 4),
                        "avg_answer_similarity": round(avg_similarity, 4),
                        "p95_latency_delta_ms": round(p95_delta_ms, 3),
                        "error_count": error_count,
                    },
                }
                self._last_gate_decision = decision
                return decision

            prev_weight = self._canary_weight_pct
            next_weight = prev_weight
            if auto_adjust:
                higher_stages = [s for s in ROLLOUT_STAGES if s > prev_weight]
                next_weight = higher_stages[0] if higher_stages else 100
                self._canary_weight_pct = next_weight
                self._state = "COMPLETED" if next_weight == 100 else "ACTIVE"
                if next_weight > prev_weight:
                    self._promotions += 1

            decision = {
                "action": "PROMOTE" if next_weight > prev_weight else "STEADY",
                "previous_weight_pct": prev_weight,
                "canary_weight_pct": self._canary_weight_pct,
                "state": self._state,
                "metrics": {
                    "samples": n,
                    "avg_citation_overlap": round(avg_overlap, 4),
                    "avg_answer_similarity": round(avg_similarity, 4),
                    "p95_latency_delta_ms": round(p95_delta_ms, 3),
                    "error_count": error_count,
                },
            }
            self._last_gate_decision = decision
            return decision

    def reset_rollout(self, weight_pct: int = 10) -> dict[str, Any]:
        if not (0 <= weight_pct <= 100):
            raise ValueError("weight_pct must be between 0 and 100")
        with self._lock:
            self._canary_weight_pct = int(weight_pct)
            self._state = "ACTIVE" if weight_pct > 0 else "IDLE"
            self._samples.clear()
            self._last_gate_decision = None
            return {
                "status": "reset",
                "canary_weight_pct": self._canary_weight_pct,
                "state": self._state,
            }

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._samples)
            avg_overlap = (
                sum(s["citation_overlap"] for s in self._samples) / n if n > 0 else 1.0
            )
            avg_delta = (
                sum(s["latency_delta_ms"] for s in self._samples) / n if n > 0 else 0.0
            )
            return {
                "state": self._state,
                "canary_weight_pct": self._canary_weight_pct,
                "total_requests": self._total_requests,
                "shadowed_requests": self._shadowed_requests,
                "canary_served": self._canary_served,
                "window_samples": n,
                "avg_citation_overlap": round(avg_overlap, 4),
                "avg_latency_delta_ms": round(avg_delta, 3),
                "promotions_total": self._promotions,
                "rollbacks_total": self._rollbacks,
                "last_gate_decision": self._last_gate_decision,
            }
