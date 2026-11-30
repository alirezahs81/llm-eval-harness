from llm_eval_harness.core.models import EvalCase
from llm_eval_harness.reports.html_report import write_html_report
from llm_eval_harness.reports.json_report import write_json_report
from llm_eval_harness.runners.evaluator import Evaluator


def test_write_reports(tmp_path):
    run = Evaluator(generate_answers=False).run(
        [
            EvalCase(
                question="policy",
                answer="policy allows refunds",
                contexts=["policy allows refunds within 14 days"],
            )
        ]
    )
    html = write_html_report(run, tmp_path / "r.html")
    js = write_json_report(run, tmp_path / "r.json")
    assert html.exists()
    assert js.exists()
    assert "LLM Evaluation Report" in html.read_text(encoding="utf-8")
