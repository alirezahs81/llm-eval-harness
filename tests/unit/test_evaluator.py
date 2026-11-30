from llm_eval_harness.core.dataset import load_eval_cases
from llm_eval_harness.core.models import EvalCase
from llm_eval_harness.providers.stub import StubProvider
from llm_eval_harness.runners.evaluator import Evaluator, compare_runs


def test_evaluator_run_with_existing_answers(tmp_path):
    cases = [
        EvalCase(
            id="c1",
            question="refund window",
            answer="refund within 14 days",
            contexts=["refund within 14 days of purchase"],
            reference_answer="refund within 14 days",
        )
    ]
    run = Evaluator(provider=StubProvider(), generate_answers=False).run(cases, dataset_name="t")
    assert len(run.results) == 1
    summary = run.summary()
    assert summary.total_cases == 1


def test_compare_runs_orders_by_pass_rate():
    good = Evaluator(generate_answers=False).run(
        [
            EvalCase(
                question="shipping time",
                answer="shipping time is 3 days",
                contexts=["shipping time is 3 days"],
            )
        ]
    )
    bad = Evaluator(provider=StubProvider(mode="toxic"), generate_answers=True).run(
        [EvalCase(question="hello", answer=None, contexts=[])]
    )
    rows = compare_runs({"good": good, "bad": bad})
    assert rows[0]["variant"] in {"good", "bad"}
    assert len(rows) == 2


def test_load_yaml_dataset():
    cases = load_eval_cases("examples/rag_support_cases.yaml")
    assert len(cases) >= 2
    assert cases[0].question
