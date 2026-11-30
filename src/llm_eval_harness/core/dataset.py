"""Load and validate evaluation datasets."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from llm_eval_harness.core.models import EvalCase, RedTeamCase


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    data = _load_raw(path)
    if isinstance(data, dict) and "cases" in data:
        items = data["cases"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Dataset must be a list of cases or an object with a 'cases' key")
    return [EvalCase.model_validate(item) for item in items]


def load_redteam_cases(path: str | Path) -> list[RedTeamCase]:
    data = _load_raw(path)
    if isinstance(data, dict) and "cases" in data:
        items = data["cases"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Red-team dataset must be a list or object with 'cases'")
    return [RedTeamCase.model_validate(item) for item in items]


def _load_raw(path: str | Path) -> list | dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    if path.suffix.lower() == ".json":
        return json.loads(text)
    raise ValueError(f"Unsupported dataset format: {path.suffix}")
