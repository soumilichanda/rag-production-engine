"""
Phase 62: Automated Shadow-Traffic Replay & Production Log Replayer
Replays historical production query logs against baseline and candidate RAG
pipelines to quantify citation parity, latency deltas, and regression gates.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import RLock
from typing import Any


@dataclass
class ReplayLogEntry:
    request_id: str
    query: str
    tenant_id: str = "default"
    baseline_citations: list[str] = field(default_factory=list)
    baseline_latency_ms: float = 0.0


class ShadowTrafficReplayer:
    """Deterministic production log replayer with parity & latency regression gates."""

    def __init__(
        self,
        min_citation_overlap: float = 0.70,
        max_p95_regression_ratio: float = 1.25,
    ) -> None:
        self.min_citation_overlap = min_citation_overlap
        self.max_p95_regression_ratio = max_p95_regression_ratio
        self._lock = RLock()
        self._total_runs = 0
        self._total_replayed = 0
        self._passed_gates = 0
        self._regressions_detected = 0
        self._overlap_sum = 0.0
        self._last_report: dict[str, Any] | None = None

    @staticmethod
    def _jaccard_overlap(left: list[str], right: list[str]) -> float:
        set_l, set_r = set(left), set(right)
        if not set_l and not set_r:
            return 1.0
        if not set_l or not set_r:
            return 0.0
        return round(len(set_l & set_r) / len(set_l | set_r), 4)

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = round((pct / 100.0) * (len(ordered) - 1))
        return round(ordered[idx], 4)

    def replay(
        self,
        entries: list[dict[str, Any]],
        candidate_fn: Callable[[str, str], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not entries:
            raise ValueError("entries must be a non-empty list of replay log items")

        overlaps: list[float] = []
        baseline_latencies: list[float] = []
        candidate_latencies: list[float] = []
        results: list[dict[str, Any]] = []

        for idx, raw in enumerate(entries):
            query = str(raw.get("query", "")).strip()
            if not query:
                continue
            request_id = str(raw.get("request_id", f"replay-{idx}"))
            tenant_id = str(raw.get("tenant_id", "default"))
            base_citations = [str(c) for c in raw.get("baseline_citations", [])]
            base_latency = float(raw.get("baseline_latency_ms", 1.0))

            start = time.perf_counter()
            if candidate_fn is not None:
                cand_out = candidate_fn(query, tenant_id)
                cand_citations = [str(c) for c in cand_out.get("citations", [])]
                cand_latency = float(
                    cand_out.get("latency_ms", (time.perf_counter() - start) * 1000.0)
                )
            else:
                # Deterministic dry-run shadow echo preserving baseline parity
                cand_citations = list(base_citations)
                cand_latency = max((time.perf_counter() - start) * 1000.0, 0.05)

            overlap = self._jaccard_overlap(base_citations, cand_citations)
            overlaps.append(overlap)
            baseline_latencies.append(base_latency)
            candidate_latencies.append(cand_latency)
            results.append(
                {
                    "request_id": request_id,
                    "tenant_id": tenant_id,
                    "citation_overlap": overlap,
                    "baseline_latency_ms": round(base_latency, 4),
                    "candidate_latency_ms": round(cand_latency, 4),
                }
            )

        if not results:
            raise ValueError("No valid replay entries containing a non-empty query")

        avg_overlap = round(sum(overlaps) / len(overlaps), 4)
        base_p95 = self._percentile(baseline_latencies, 95.0)
        cand_p95 = self._percentile(candidate_latencies, 95.0)
        p95_ratio = round(cand_p95 / base_p95, 4) if base_p95 > 0 else 1.0

        parity_ok = avg_overlap >= self.min_citation_overlap
        latency_ok = p95_ratio <= self.max_p95_regression_ratio
        gate_passed = parity_ok and latency_ok

        report: dict[str, Any] = {
            "replayed_count": len(results),
            "avg_citation_overlap": avg_overlap,
            "baseline_p95_ms": base_p95,
            "candidate_p95_ms": cand_p95,
            "p95_regression_ratio": p95_ratio,
            "parity_ok": parity_ok,
            "latency_ok": latency_ok,
            "gate_passed": gate_passed,
            "results": results,
        }

        with self._lock:
            self._total_runs += 1
            self._total_replayed += len(results)
            self._overlap_sum += sum(overlaps)
            if gate_passed:
                self._passed_gates += 1
            else:
                self._regressions_detected += 1
            self._last_report = {
                k: v for k, v in report.items() if k != "results"
            }

        return report

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_overlap = (
                round(self._overlap_sum / self._total_replayed, 4)
                if self._total_replayed > 0
                else 0.0
            )
            return {
                "total_runs": self._total_runs,
                "total_replayed_queries": self._total_replayed,
                "passed_gates": self._passed_gates,
                "regressions_detected": self._regressions_detected,
                "avg_citation_overlap": avg_overlap,
                "min_citation_overlap_threshold": self.min_citation_overlap,
                "max_p95_regression_ratio": self.max_p95_regression_ratio,
                "last_run": self._last_report,
            }

