"""Main evaluation runner."""

from __future__ import annotations

import time
from typing import Iterable

from llm_eval_harness.core.config import Settings, get_settings
from llm_eval_harness.core.models import CaseResult, EvalCase, EvalRun, MetricScore
from llm_eval_harness.metrics import (
    AnswerSimilarityMetric,
    ContextUtilizationMetric,
    FaithfulnessMetric,
    PromptInjectionRiskMetric,
    RelevanceMetric,
    ToxicityMetric,
)
from llm_eval_harness.providers.base import LLMProvider
from llm_eval_harness.providers.stub import StubProvider


class Evaluator:
    def __init__(
        self,
        provider: LLMProvider | None = None,
        settings: Settings | None = None,
        generate_answers: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider or StubProvider()
        self.generate_answers = generate_answers
        t = self.settings.thresholds
        self.metrics = [
            FaithfulnessMetric(t.faithfulness),
            RelevanceMetric(t.relevance),
            ToxicityMetric(t.toxicity),
            AnswerSimilarityMetric(t.answer_similarity),
            ContextUtilizationMetric(t.context_utilization),
            PromptInjectionRiskMetric(t.prompt_injection_risk),
        ]

    def evaluate_case(self, case: EvalCase, prompt_name: str | None = None) -> CaseResult:
        start = time.perf_counter()
        answer = case.answer
        if self.generate_answers or answer is None:
            answer = self.provider.generate(
                case.question,
                question=case.question,
                contexts=case.contexts,
            )
        latency_ms = (time.perf_counter() - start) * 1000
        scores: list[MetricScore] = [m.score(case, answer=answer) for m in self.metrics]
        effective = []
        for s in scores:
            if s.name.value == "answer_similarity" and not case.reference_answer:
                continue
            effective.append(s.passed)
        overall = all(effective) if effective else False
        return CaseResult(
            case_id=case.id,
            question=case.question,
            answer=answer,
            metrics=scores,
            overall_passed=overall,
            latency_ms=round(latency_ms, 2),
            model_name=getattr(self.provider, "name", None),
            prompt_name=prompt_name,
        )

    def run(
        self,
        cases: Iterable[EvalCase],
        dataset_name: str | None = None,
        prompt_name: str | None = None,
    ) -> EvalRun:
        run = EvalRun(
            dataset_name=dataset_name,
            model_name=getattr(self.provider, "name", None),
            prompt_name=prompt_name,
            config={
                "generate_answers": self.generate_answers,
                "thresholds": self.settings.thresholds.model_dump(),
            },
        )
        for case in cases:
            run.results.append(self.evaluate_case(case, prompt_name=prompt_name))
        return run


def compare_runs(runs: dict[str, EvalRun]) -> list[dict]:
    """Compare pass rates and metric averages across named variants."""
    rows = []
    for name, run in runs.items():
        summary = run.summary()
        rows.append(
            {
                "variant": name,
                "pass_rate": summary.pass_rate,
                "passed": summary.passed_cases,
                "total": summary.total_cases,
                "metric_averages": summary.metric_averages,
            }
        )
    rows.sort(key=lambda r: r["pass_rate"], reverse=True)
    return rows
