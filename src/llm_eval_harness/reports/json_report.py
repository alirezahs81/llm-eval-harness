"""JSON report helpers."""

from __future__ import annotations

import json
from pathlib import Path

from llm_eval_harness.core.models import EvalRun


def write_json_report(run: EvalRun, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": run.summary().model_dump(mode="json"),
        "results": [r.model_dump(mode="json") for r in run.results],
        "config": run.config,
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
