"""Configuration for thresholds and runtime behavior."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field


class MetricThresholds(BaseModel):
    faithfulness: float = 0.7
    relevance: float = 0.6
    toxicity: float = 0.3  # lower is better; pass if score <= threshold
    answer_similarity: float = 0.5
    context_utilization: float = 0.4
    prompt_injection_risk: float = 0.5  # lower is better


class Settings(BaseModel):
    report_dir: str = "reports"
    default_model_name: str = "stub"
    max_cases: int = 1000
    thresholds: MetricThresholds = Field(default_factory=MetricThresholds)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            report_dir=os.getenv("LLM_EVAL_REPORT_DIR", "reports"),
            default_model_name=os.getenv("LLM_EVAL_DEFAULT_MODEL_NAME", "stub"),
            max_cases=int(os.getenv("LLM_EVAL_MAX_CASES", "1000")),
        )


def get_settings() -> Settings:
    return Settings.from_env()
