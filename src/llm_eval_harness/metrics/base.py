"""Base metric interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from llm_eval_harness.core.models import EvalCase, MetricScore


class BaseMetric(ABC):
    name: str

    @abstractmethod
    def score(self, case: EvalCase, answer: str | None = None) -> MetricScore:
        raise NotImplementedError
