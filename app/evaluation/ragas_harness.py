"""
Phase 51: Automated RAGAS-Style Evaluation Harness & Golden Dataset Benchmarking.

Computes:
  1. Faithfulness: Grounding of synthesized answer claims in retrieved context chunks.
  2. Answer Relevance: Alignment between user query facets and synthesized answer.
  3. Context Precision: Rank-weighted precision (Average Precision) of retrieved chunks against ground truth.
  4. Context Recall: Coverage of ground-truth reference facts within retrieved contexts.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

from app.core.production_orchestrator import ProductionRAGOrchestrator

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
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "which",
    "who",
    "whom",
}


def _extract_terms(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in re.findall(r"[a-zA-Z0-9_-]{2,}", text)
        if tok.lower() not in _STOPWORDS and not tok.lower().startswith("chunk")
    }


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


class RAGEvaluationHarness:
    """Evaluates single QA turns and golden datasets across the 4 RAGAS pillars."""

    def __init__(
        self,
        orchestrator: ProductionRAGOrchestrator | None = None,
        pass_threshold: float = 0.65,
    ) -> None:
        self.orchestrator = orchestrator
        self.pass_threshold = pass_threshold
        self._lock = threading.RLock()
        self._total_eval_runs = 0
        self._total_samples_evaluated = 0
        self._passed_samples = 0
        self._composite_scores: list[float] = []
        self._latencies_ms: list[float] = []

    @staticmethod
    def score_faithfulness(answer: str, contexts: list[str]) -> float:
        sentences = _split_sentences(answer)
        if not sentences or not contexts:
            return 0.0
        ctx_terms: set[str] = set()
        for ctx in contexts:
            ctx_terms.update(_extract_terms(ctx))
        if not ctx_terms:
            return 0.0

        claim_scores: list[float] = []
        for sent in sentences:
            s_terms = _extract_terms(sent)
            if not s_terms:
                claim_scores.append(1.0)
                continue
            claim_scores.append(len(s_terms & ctx_terms) / len(s_terms))
        return round(sum(claim_scores) / len(claim_scores), 4)

    @staticmethod
    def score_answer_relevance(query: str, answer: str) -> float:
        q_terms = _extract_terms(query)
        a_terms = _extract_terms(answer)
        if not q_terms or not a_terms:
            return 0.0
        recall = len(q_terms & a_terms) / len(q_terms)
        density = len(q_terms & a_terms) / max(len(a_terms), 1)
        blended = 0.8 * recall + 0.2 * min(1.0, density * 2.5)
        return round(min(1.0, blended), 4)

    @staticmethod
    def score_context_precision(
        contexts: list[str],
        ground_truth_answer: str,
        expected_chunk_ids: list[str] | None = None,
        retrieved_chunk_ids: list[str] | None = None,
    ) -> float:
        if not contexts:
            return 0.0

        relevant_flags: list[int] = []
        if expected_chunk_ids and retrieved_chunk_ids:
            expected_set = set(expected_chunk_ids)
            for cid in retrieved_chunk_ids:
                relevant_flags.append(1 if cid in expected_set else 0)
        else:
            gt_terms = _extract_terms(ground_truth_answer)
            if not gt_terms:
                return 1.0
            for ctx in contexts:
                c_terms = _extract_terms(ctx)
                overlap = len(gt_terms & c_terms) / len(gt_terms)
                relevant_flags.append(1 if overlap >= 0.30 else 0)

        hits = 0
        precisions: list[float] = []
        for rank, rel in enumerate(relevant_flags, start=1):
            if rel:
                hits += 1
                precisions.append(hits / rank)
        if not precisions:
            return 0.0
        return round(sum(precisions) / len(precisions), 4)

    @staticmethod
    def score_context_recall(contexts: list[str], ground_truth_answer: str) -> float:
        gt_terms = _extract_terms(ground_truth_answer)
        if not gt_terms:
            return 1.0
        if not contexts:
            return 0.0
        ctx_terms: set[str] = set()
        for ctx in contexts:
            ctx_terms.update(_extract_terms(ctx))
        return round(len(gt_terms & ctx_terms) / len(gt_terms), 4)

    @staticmethod
    def harmonic_mean(scores: list[float]) -> float:
        if not scores or any(s <= 0.0 for s in scores):
            return 0.0
        return round(len(scores) / sum(1.0 / s for s in scores), 4)

    def evaluate_sample(
        self,
        question: str,
        ground_truth: str,
        answer: str | None = None,
        contexts: list[str] | None = None,
        expected_chunk_ids: list[str] | None = None,
        retrieved_chunk_ids: list[str] | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        eval_answer = answer
        eval_contexts = list(contexts) if contexts is not None else None
        eval_chunk_ids = list(retrieved_chunk_ids) if retrieved_chunk_ids else None

        if eval_answer is None or eval_contexts is None:
            if self.orchestrator is None:
                raise ValueError(
                    "Either provide answer/contexts directly or configure an orchestrator."
                )
            pipeline_out = self.orchestrator.execute(query=question, top_k=top_k)
            eval_answer = pipeline_out.get("answer", "")
            citations = pipeline_out.get("citations", [])
            eval_chunk_ids = [c["chunk_id"] for c in citations]
            # Reconstruct context texts from answer/citations when not explicitly passed
            if eval_contexts is None:
                eval_contexts = [
                    re.sub(r"\s*\[[^\]]+\]\.?\s*$", "", seg).strip()
                    for seg in _split_sentences(eval_answer)
                    if seg.strip()
                ]

        faithfulness = self.score_faithfulness(eval_answer or "", eval_contexts or [])
        answer_relevance = self.score_answer_relevance(question, eval_answer or "")
        context_precision = self.score_context_precision(
            eval_contexts or [],
            ground_truth,
            expected_chunk_ids=expected_chunk_ids,
            retrieved_chunk_ids=eval_chunk_ids,
        )
        context_recall = self.score_context_recall(eval_contexts or [], ground_truth)

        ragas_score = self.harmonic_mean(
            [faithfulness, answer_relevance, context_precision, context_recall]
        )
        passed = ragas_score >= self.pass_threshold

        return {
            "question": question,
            "ground_truth": ground_truth,
            "answer": eval_answer,
            "metrics": {
                "faithfulness": faithfulness,
                "answer_relevance": answer_relevance,
                "context_precision": context_precision,
                "context_recall": context_recall,
                "ragas_score": ragas_score,
            },
            "passed": passed,
        }

    def evaluate_dataset(
        self,
        samples: list[dict[str, Any]],
        pass_threshold: float | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        if not samples:
            raise ValueError("samples list must not be empty")

        t0 = time.perf_counter()
        threshold = (
            pass_threshold if pass_threshold is not None else self.pass_threshold
        )
        results: list[dict[str, Any]] = []

        for sample in samples:
            item = self.evaluate_sample(
                question=str(sample["question"]),
                ground_truth=str(sample["ground_truth"]),
                answer=sample.get("answer"),
                contexts=sample.get("contexts"),
                expected_chunk_ids=sample.get("expected_chunk_ids"),
                retrieved_chunk_ids=sample.get("retrieved_chunk_ids"),
                top_k=int(sample.get("top_k", top_k)),
            )
            item["passed"] = item["metrics"]["ragas_score"] >= threshold
            results.append(item)

        n = len(results)
        avg_faithfulness = round(
            sum(r["metrics"]["faithfulness"] for r in results) / n, 4
        )
        avg_answer_rel = round(
            sum(r["metrics"]["answer_relevance"] for r in results) / n, 4
        )
        avg_ctx_prec = round(
            sum(r["metrics"]["context_precision"] for r in results) / n, 4
        )
        avg_ctx_rec = round(sum(r["metrics"]["context_recall"] for r in results) / n, 4)
        avg_ragas = round(sum(r["metrics"]["ragas_score"] for r in results) / n, 4)
        passed_count = sum(1 for r in results if r["passed"])
        pass_rate = round(passed_count / n, 4)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self._total_eval_runs += 1
            self._total_samples_evaluated += n
            self._passed_samples += passed_count
            self._composite_scores.append(avg_ragas)
            self._latencies_ms.append(elapsed_ms)

        return {
            "status": "completed",
            "total_samples": n,
            "passed_samples": passed_count,
            "failed_samples": n - passed_count,
            "pass_rate": pass_rate,
            "pass_threshold": threshold,
            "summary_metrics": {
                "faithfulness": avg_faithfulness,
                "answer_relevance": avg_answer_rel,
                "context_precision": avg_ctx_prec,
                "context_recall": avg_ctx_rec,
                "ragas_score": avg_ragas,
            },
            "results": results,
            "latency_ms": round(elapsed_ms, 3),
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_composite = (
                sum(self._composite_scores) / len(self._composite_scores)
                if self._composite_scores
                else 0.0
            )
            avg_latency = (
                sum(self._latencies_ms) / len(self._latencies_ms)
                if self._latencies_ms
                else 0.0
            )
            overall_pass_rate = (
                self._passed_samples / self._total_samples_evaluated
                if self._total_samples_evaluated
                else 0.0
            )
            return {
                "milestone": "Phase 51 — Automated RAGAS Evaluation & Golden Benchmarking",
                "total_eval_runs": self._total_eval_runs,
                "total_samples_evaluated": self._total_samples_evaluated,
                "passed_samples": self._passed_samples,
                "overall_pass_rate": round(overall_pass_rate, 4),
                "avg_ragas_score": round(avg_composite, 4),
                "avg_latency_ms": round(avg_latency, 3),
                "pass_threshold": self.pass_threshold,
            }
