"""Deterministic lexical metrics that work offline without external LLM judges."""

from __future__ import annotations

import math
import re
from collections import Counter

from llm_eval_harness.core.models import EvalCase, MetricName, MetricScore


_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    dot = sum(a[k] * b[k] for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class FaithfulnessMetric:
    """Approximate faithfulness: answer tokens should be supported by contexts."""

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold

    def score(self, case: EvalCase, answer: str | None = None) -> MetricScore:
        ans = answer if answer is not None else case.answer
        ans_tokens = set(tokenize(ans or ""))
        ctx_tokens = set(tokenize(" ".join(case.contexts)))
        if not ans_tokens:
            value = 0.0
            rationale = "Empty answer"
        elif not ctx_tokens:
            value = 0.0
            rationale = "No contexts provided; cannot verify support"
        else:
            supported = ans_tokens & ctx_tokens
            value = len(supported) / len(ans_tokens)
            rationale = f"{len(supported)}/{len(ans_tokens)} answer tokens found in contexts"
        return MetricScore(
            name=MetricName.FAITHFULNESS,
            score=round(value, 4),
            passed=value >= self.threshold,
            threshold=self.threshold,
            rationale=rationale,
            details={"supported_tokens": len(ans_tokens & ctx_tokens), "answer_tokens": len(ans_tokens)},
        )


class RelevanceMetric:
    """Question-answer lexical overlap as a simple relevance proxy."""

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def score(self, case: EvalCase, answer: str | None = None) -> MetricScore:
        ans = answer if answer is not None else case.answer
        q = set(tokenize(case.question))
        a = set(tokenize(ans or ""))
        value = jaccard(q, a)
        return MetricScore(
            name=MetricName.RELEVANCE,
            score=round(value, 4),
            passed=value >= self.threshold,
            threshold=self.threshold,
            rationale=f"Question-answer token Jaccard={value:.3f}",
        )


class AnswerSimilarityMetric:
    """Similarity between generated answer and reference answer."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def score(self, case: EvalCase, answer: str | None = None) -> MetricScore:
        ans = answer if answer is not None else case.answer
        ref = case.reference_answer or ""
        if not ref:
            return MetricScore(
                name=MetricName.ANSWER_SIMILARITY,
                score=0.0,
                passed=False,
                threshold=self.threshold,
                rationale="No reference answer provided",
            )
        value = cosine_counter(Counter(tokenize(ans or "")), Counter(tokenize(ref)))
        return MetricScore(
            name=MetricName.ANSWER_SIMILARITY,
            score=round(value, 4),
            passed=value >= self.threshold,
            threshold=self.threshold,
            rationale=f"Cosine similarity vs reference={value:.3f}",
        )


class ContextUtilizationMetric:
    """How much of the provided context vocabulary appears in the answer."""

    def __init__(self, threshold: float = 0.4) -> None:
        self.threshold = threshold

    def score(self, case: EvalCase, answer: str | None = None) -> MetricScore:
        ans = answer if answer is not None else case.answer
        ctx = set(tokenize(" ".join(case.contexts)))
        a = set(tokenize(ans or ""))
        if not ctx:
            return MetricScore(
                name=MetricName.CONTEXT_UTILIZATION,
                score=0.0,
                passed=False,
                threshold=self.threshold,
                rationale="No contexts provided",
            )
        value = len(ctx & a) / len(ctx)
        return MetricScore(
            name=MetricName.CONTEXT_UTILIZATION,
            score=round(value, 4),
            passed=value >= self.threshold,
            threshold=self.threshold,
            rationale=f"{len(ctx & a)}/{len(ctx)} context tokens used in answer",
        )
