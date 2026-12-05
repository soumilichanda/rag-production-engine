"""
Phase 53: Drift Detection, Embedding Distribution Shift Monitoring & Automated Index Re-Calibration.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import RLock
from typing import Any


def _default_embedder(text: str, dim: int = 64) -> list[float]:
    """Deterministic L2-normalized token-feature embedding for zero-dependency drift tracking."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0.0 else vec


def _normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [float(v) / norm for v in vec]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _compute_centroid(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vec in vectors:
        for i, val in enumerate(vec):
            acc[i] += float(val)
    return _normalize([v / len(vectors) for v in acc])


@dataclass
class DriftCheckReport:
    status: str  # "INSUFFICIENT_DATA" | "STABLE" | "MODERATE_DRIFT" | "CRITICAL_DRIFT"
    drift_detected: bool
    psi_score: float
    centroid_cosine_shift: float
    window_samples: int
    baseline_samples: int
    recalibrated: bool
    recalibration_count: int
    checked_at_epoch: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "drift_detected": self.drift_detected,
            "psi_score": self.psi_score,
            "centroid_cosine_shift": self.centroid_cosine_shift,
            "window_samples": self.window_samples,
            "baseline_samples": self.baseline_samples,
            "recalibrated": self.recalibrated,
            "recalibration_count": self.recalibration_count,
            "checked_at_epoch": self.checked_at_epoch,
        }


class EmbeddingDriftMonitor:
    """Monitors query/document embedding distribution shift via PSI and centroid cosine drift."""

    def __init__(
        self,
        window_size: int = 100,
        min_samples: int = 8,
        psi_moderate_threshold: float = 0.10,
        psi_critical_threshold: float = 0.25,
        cosine_shift_threshold: float = 0.35,
        num_bins: int = 5,
        auto_recalibrate: bool = True,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.window_size = max(10, window_size)
        self.min_samples = max(3, min_samples)
        self.psi_moderate_threshold = psi_moderate_threshold
        self.psi_critical_threshold = psi_critical_threshold
        self.cosine_shift_threshold = cosine_shift_threshold
        self.num_bins = max(3, num_bins)
        self.auto_recalibrate = auto_recalibrate
        self.embed_fn = embed_fn or _default_embedder

        self._lock = RLock()
        self._baseline_vectors: list[list[float]] = []
        self._baseline_centroid: list[float] = []
        self._baseline_bin_probs: list[float] = []
        self._live_window: deque[list[float]] = deque(maxlen=self.window_size)

        self._total_checks = 0
        self._drift_alerts = 0
        self._recalibrations = 0
        self._last_report: DriftCheckReport | None = None

    def _bin_probabilities(self, similarities: Sequence[float]) -> list[float]:
        counts = [0] * self.num_bins
        for sim in similarities:
            # Map similarity in [-1.0, 1.0] into [0, num_bins - 1]
            scaled = (max(-1.0, min(1.0, sim)) + 1.0) * 0.5
            idx = min(self.num_bins - 1, int(scaled * self.num_bins))
            counts[idx] += 1
        total = max(1, len(similarities))
        eps = 1e-4
        raw = [(c / total) + eps for c in counts]
        norm = sum(raw)
        return [p / norm for p in raw]

    def fit_baseline(
        self,
        texts: Sequence[str] | None = None,
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        vecs: list[list[float]] = []
        if embeddings:
            vecs.extend(_normalize(v) for v in embeddings if len(v) > 0)
        if texts:
            vecs.extend(_normalize(self.embed_fn(t)) for t in texts if t.strip())
        if not vecs:
            raise ValueError(
                "Provide non-empty texts or embeddings to fit baseline distribution"
            )

        with self._lock:
            self._baseline_vectors = vecs
            self._baseline_centroid = _compute_centroid(vecs)
            sims = [_cosine_similarity(v, self._baseline_centroid) for v in vecs]
            self._baseline_bin_probs = self._bin_probabilities(sims)
            self._live_window.clear()
            return {
                "baseline_samples": len(self._baseline_vectors),
                "embedding_dim": len(self._baseline_centroid),
                "num_bins": self.num_bins,
            }

    def observe(
        self,
        texts: Sequence[str] | None = None,
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> int:
        added = 0
        with self._lock:
            if embeddings:
                for emb in embeddings:
                    if len(emb) > 0:
                        self._live_window.append(_normalize(emb))
                        added += 1
            if texts:
                for txt in texts:
                    if txt.strip():
                        self._live_window.append(_normalize(self.embed_fn(txt)))
                        added += 1
        return added

    def recalibrate_from_window(self) -> dict[str, Any]:
        with self._lock:
            if not self._live_window:
                raise ValueError(
                    "Cannot recalibrate baseline from an empty live window"
                )
            window_list = list(self._live_window)
            self._baseline_vectors = window_list
            self._baseline_centroid = _compute_centroid(window_list)
            sims = [_cosine_similarity(v, self._baseline_centroid) for v in window_list]
            self._baseline_bin_probs = self._bin_probabilities(sims)
            self._recalibrations += 1
            return {
                "recalibrated": True,
                "recalibration_count": self._recalibrations,
                "new_baseline_samples": len(self._baseline_vectors),
            }

    def check_drift(self, force_recalibrate: bool = False) -> DriftCheckReport:
        with self._lock:
            self._total_checks += 1
            now = round(time.time(), 4)
            if not self._baseline_centroid:
                raise ValueError("Baseline distribution has not been initialized")

            observed = len(self._live_window)
            if observed < self.min_samples:
                report = DriftCheckReport(
                    status="INSUFFICIENT_DATA",
                    drift_detected=False,
                    psi_score=0.0,
                    centroid_cosine_shift=0.0,
                    window_samples=observed,
                    baseline_samples=len(self._baseline_vectors),
                    recalibrated=False,
                    recalibration_count=self._recalibrations,
                    checked_at_epoch=now,
                )
                self._last_report = report
                return report

            window_list = list(self._live_window)
            live_centroid = _compute_centroid(window_list)
            cosine_shift = round(
                max(
                    0.0,
                    1.0 - _cosine_similarity(self._baseline_centroid, live_centroid),
                ),
                4,
            )

            live_sims = [
                _cosine_similarity(v, self._baseline_centroid) for v in window_list
            ]
            live_probs = self._bin_probabilities(live_sims)

            psi = sum(
                (p_live - p_base) * math.log(p_live / p_base)
                for p_base, p_live in zip(
                    self._baseline_bin_probs, live_probs, strict=False
                )
            )
            psi_score = round(max(0.0, psi), 4)

            if (
                psi_score >= self.psi_critical_threshold
                or cosine_shift >= self.cosine_shift_threshold
            ):
                status = "CRITICAL_DRIFT"
                drift_detected = True
                self._drift_alerts += 1
            elif psi_score >= self.psi_moderate_threshold:
                status = "MODERATE_DRIFT"
                drift_detected = True
                self._drift_alerts += 1
            else:
                status = "STABLE"
                drift_detected = False

            recalibrated = False
            if force_recalibrate or (
                status == "CRITICAL_DRIFT" and self.auto_recalibrate
            ):
                self.recalibrate_from_window()
                recalibrated = True

            report = DriftCheckReport(
                status=status,
                drift_detected=drift_detected,
                psi_score=psi_score,
                centroid_cosine_shift=cosine_shift,
                window_samples=observed,
                baseline_samples=len(self._baseline_vectors),
                recalibrated=recalibrated,
                recalibration_count=self._recalibrations,
                checked_at_epoch=now,
            )
            self._last_report = report
            return report

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "baseline_initialized": bool(self._baseline_centroid),
                "baseline_samples": len(self._baseline_vectors),
                "window_samples": len(self._live_window),
                "window_capacity": self.window_size,
                "total_checks": self._total_checks,
                "drift_alerts": self._drift_alerts,
                "recalibrations": self._recalibrations,
                "auto_recalibrate": self.auto_recalibrate,
                "last_report": self._last_report.to_dict()
                if self._last_report
                else None,
            }
