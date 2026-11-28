from evalforge.core.runner import EvaluationRunner
from evalforge.core.schemas import EvaluationCase


def test_runner_records_metrics_passes_and_failures():
    cases = [
        EvaluationCase(
            id="one",
            prompt="Question",
            reference_answer="Exact answer",
            required_keywords=["exact", "answer"],
        ),
        EvaluationCase(
            id="two",
            prompt="Question",
            reference_answer="Other answer",
            required_keywords=["other"],
        ),
    ]

    run = EvaluationRunner().run(
        cases,
        {"one": "Exact answer", "two": "Wrong response"},
        experiment_name="test",
        dataset_path="test.jsonl",
    )

    assert run.status == "completed"
    assert run.pass_rate == 0.5
    assert run.aggregate_metrics["exact_match"] == 0.5
    assert run.failure_case_ids == ["two"]
    assert run.results[0].passed is True
    assert run.results[1].passed is False


def test_runner_requires_prediction_for_every_case():
    case = EvaluationCase(id="one", prompt="Question", reference_answer="Answer")
    try:
        EvaluationRunner().run(
            [case], {}, experiment_name="test", dataset_path="test.jsonl"
        )
    except ValueError as exc:
        assert "Missing prediction" in str(exc)
    else:
        raise AssertionError("Expected missing prediction error")
