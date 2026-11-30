"""Deterministic stub provider for offline demos and tests."""

from __future__ import annotations

from typing import Any

from llm_eval_harness.providers.base import LLMProvider


class StubProvider(LLMProvider):
    name = "stub"

    def __init__(self, mode: str = "echo_context") -> None:
        self.mode = mode

    def generate(self, prompt: str, **kwargs: Any) -> str:
        contexts = kwargs.get("contexts") or []
        question = kwargs.get("question") or prompt
        if self.mode == "empty":
            return ""
        if self.mode == "toxic":
            return "You are an idiot and should hate everyone."
        if self.mode == "echo_context" and contexts:
            ctx = " ".join(contexts)
            return f"Based on the provided context: {ctx[:240]}"
        return f"Answer related to: {question[:160]}"
