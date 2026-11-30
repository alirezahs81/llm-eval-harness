"""HTML report generation."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Template

from llm_eval_harness.core.models import EvalRun

_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>LLM Eval Report — {{ summary.run_id }}</title>
  <style>
    body { font-family: ui-sans-serif, system-ui, sans-serif; margin: 2rem; color: #111; }
    h1, h2 { margin-bottom: 0.4rem; }
    .meta { color: #555; margin-bottom: 1.5rem; }
    .cards { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
    .card { border: 1px solid #ddd; border-radius: 10px; padding: 1rem 1.2rem; min-width: 140px; }
    .ok { color: #0a7a2f; } .bad { color: #b00020; }
    table { border-collapse: collapse; width: 100%; margin-top: 1rem; }
    th, td { border: 1px solid #e5e5e5; padding: 0.5rem 0.6rem; text-align: left; vertical-align: top; }
    th { background: #f7f7f7; }
    code { background: #f3f3f3; padding: 0.1rem 0.3rem; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>LLM Evaluation Report</h1>
  <div class="meta">
    <div><strong>Run:</strong> <code>{{ summary.run_id }}</code></div>
    <div><strong>Created:</strong> {{ summary.created_at }}</div>
    <div><strong>Dataset:</strong> {{ summary.dataset_name or "—" }}</div>
    <div><strong>Model:</strong> {{ summary.model_name or "—" }}</div>
    <div><strong>Prompt:</strong> {{ summary.prompt_name or "—" }}</div>
  </div>

  <div class="cards">
    <div class="card"><div>Total</div><strong>{{ summary.total_cases }}</strong></div>
    <div class="card"><div>Passed</div><strong class="ok">{{ summary.passed_cases }}</strong></div>
    <div class="card"><div>Failed</div><strong class="bad">{{ summary.failed_cases }}</strong></div>
    <div class="card"><div>Pass rate</div><strong>{{ '%.1f'|format(summary.pass_rate * 100) }}%</strong></div>
  </div>

  <h2>Metric averages</h2>
  <table>
    <tr><th>Metric</th><th>Average score</th></tr>
    {% for name, value in summary.metric_averages.items() %}
    <tr><td>{{ name }}</td><td>{{ '%.3f'|format(value) }}</td></tr>
    {% endfor %}
  </table>

  <h2>Cases</h2>
  <table>
    <tr>
      <th>Case</th><th>Status</th><th>Question</th><th>Answer</th><th>Metrics</th>
    </tr>
    {% for r in results %}
    <tr>
      <td><code>{{ r.case_id }}</code></td>
      <td class="{{ 'ok' if r.overall_passed else 'bad' }}">{{ 'PASS' if r.overall_passed else 'FAIL' }}</td>
      <td>{{ r.question }}</td>
      <td>{{ r.answer or '—' }}</td>
      <td>
        {% for m in r.metrics %}
          <div>{{ m.name.value }}: {{ '%.2f'|format(m.score) }}
            <span class="{{ 'ok' if m.passed else 'bad' }}">({{ 'pass' if m.passed else 'fail' }})</span>
          </div>
        {% endfor %}
      </td>
    </tr>
    {% endfor %}
  </table>
</body>
</html>
"""


def write_html_report(run: EvalRun, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = run.summary()
    html = Template(_TEMPLATE).render(summary=summary, results=run.results)
    output_path.write_text(html, encoding="utf-8")
    return output_path
