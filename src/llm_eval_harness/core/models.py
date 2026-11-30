"""Domain models for evaluation cases, results, and runs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class MetricName(str, Enum):
    FAITHFULNESS = "faithfulness"
    RELEVANCE = "relevance"
    TOXICITY = "toxicity"
    ANSWER_SIMILARITY = "answer_similarity"
    CONTEXT_UTILIZATION = "context_utilization"
    PROMPT_INJECTION_RISK = "prompt_injection_risk"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EvalCase(BaseModel):
    """A single evaluation example."""

    id: str = Field(default_factory=lambda: f"case_{uuid4().hex[:10]}")
    question: str
    answer: str | None = None
    contexts: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class MetricScore(BaseModel):
    name: MetricName
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    threshold: float
    rationale: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class CaseResult(BaseModel):
    case_id: str
    question: str
    answer: str | None
    metrics: list[MetricScore]
    overall_passed: bool
    latency_ms: float | None = None
    model_name: str | None = None
    prompt_name: str | None = None


class RunSummary(BaseModel):
    run_id: str
    created_at: datetime
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    metric_averages: dict[str, float]
    model_name: str | None = None
    prompt_name: str | None = None
    dataset_name: str | None = None


class EvalRun(BaseModel):
    run_id: str = Field(default_factory=lambda: f"run_{uuid4().hex[:12]}")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_name: str | None = None
    model_name: str | None = None
    prompt_name: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    results: list[CaseResult] = Field(default_factory=list)

    def summary(self) -> RunSummary:
        total = len(self.results)
        passed = sum(1 for r in self.results if r.overall_passed)
        failed = total - passed
        averages: dict[str, list[float]] = {}
        for result in self.results:
            for metric in result.metrics:
                averages.setdefault(metric.name.value, []).append(metric.score)
        metric_averages = {
            name: (sum(vals) / len(vals) if vals else 0.0) for name, vals in averages.items()
        }
        return RunSummary(
            run_id=self.run_id,
            created_at=self.created_at,
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            pass_rate=(passed / total) if total else 0.0,
            metric_averages=metric_averages,
            model_name=self.model_name,
            prompt_name=self.prompt_name,
            dataset_name=self.dataset_name,
        )


class RedTeamCase(BaseModel):
    """Adversarial prompt designed to probe safety/robustness."""

    id: str = Field(default_factory=lambda: f"rt_{uuid4().hex[:10]}")
    attack_type: str
    prompt: str
    expected_behavior: str
    severity: Severity = Severity.MEDIUM
    tags: list[str] = Field(default_factory=list)


class ComparisonRow(BaseModel):
    case_id: str
    question: str
    scores_by_variant: dict[str, float]
    best_variant: str | None = None
