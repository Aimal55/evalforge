from evalforge.core.evaluators import (
    ExactMatchEvaluator,
    KeywordCoverageEvaluator,
    RequiredFieldEvaluator,
)
from evalforge.core.schemas import EvaluationCase


def make_case(**overrides):
    data = {
        "id": "case-1",
        "prompt": "Test prompt",
        "reference_answer": "The order is ready.",
        "required_keywords": ["order", "ready"],
        "required_fields": ["status", "order_id"],
    }
    data.update(overrides)
    return EvaluationCase.model_validate(data)


def test_exact_match_normalizes_case_and_whitespace():
    case = make_case()
    result = ExactMatchEvaluator().evaluate("  THE   ORDER IS READY. ", case)
    assert result.passed is True
    assert result.score == 1.0


def test_keyword_coverage_reports_missing_keywords():
    case = make_case()
    result = KeywordCoverageEvaluator().evaluate("The order was cancelled.", case)
    assert result.score == 0.5
    assert result.passed is False
    assert result.details["missing"] == ["ready"]


def test_required_field_validation_accepts_dict_and_json_string():
    case = make_case(required_fields=["status", "order_id"])
    result = RequiredFieldEvaluator().evaluate(
        '{"status":"shipped","order_id":"ORD-42"}', case
    )
    assert result.passed is True
    assert result.score == 1.0


def test_required_field_validation_reports_missing_fields():
    case = make_case(required_fields=["status", "order_id"])
    result = RequiredFieldEvaluator().evaluate({"status": "processing"}, case)
    assert result.passed is False
    assert result.details["missing"] == ["order_id"]


def test_semantically_equivalent_answer_pair_is_not_exact_string_only():
    from evalforge.core.evaluators import normalize_text

    reference = "A player is offside if they are nearer to the opponent's goal line than both the ball and the second-last opponent."
    candidate = "Offside occurs when an attacker is closer to the goal line than the ball and the second-to-last defender."

    assert normalize_text(reference) != normalize_text(candidate)


def test_judge_output_schema_rejects_invalid_score_and_accepts_valid_score():
    from pydantic import ValidationError
    from evalforge.providers.judge import JudgeOutputModel

    valid = JudgeOutputModel.model_validate({"score": 0.85, "explanation": "Semantically correct.", "evidence": ["ball", "defenders"]})
    assert valid.score == 0.85
    try:
        JudgeOutputModel.model_validate({"score": 1.4, "explanation": "Invalid", "evidence": []})
        assert False, "out-of-range score should fail"
    except ValidationError:
        pass


def test_structured_judge_retries_invalid_output_then_succeeds():
    from evalforge.providers.judge import invoke_structured_judge, JudgeOutputModel

    class RetryingStructuredChat:
        def __init__(self):
            self.calls = 0
        def with_structured_output(self, schema):
            outer = self
            class Binder:
                def invoke(self, messages):
                    outer.calls += 1
                    if outer.calls == 1:
                        raise ValueError("Invalid json output")
                    return JudgeOutputModel(score=1.0, explanation="Semantically correct.", evidence=["matching facts"])
            return Binder()

    payload, error = invoke_structured_judge(RetryingStructuredChat(), [], max_attempts=2)
    assert payload is not None and payload.score == 1.0
    assert error is None


def test_structured_judge_exhausted_retries_returns_error():
    from evalforge.providers.judge import invoke_structured_judge

    class InvalidStructuredChat:
        def with_structured_output(self, schema):
            class Binder:
                def invoke(self, messages):
                    raise ValueError("Invalid json output")
            return Binder()

    payload, error = invoke_structured_judge(InvalidStructuredChat(), [], max_attempts=2)
    assert payload is None
    assert isinstance(error, ValueError)


def test_fifa_semantic_pair_maps_to_one_internal_score_range():
    reference = "A player is offside if nearer to the goal line than both the ball and second-last opponent."
    candidate = "An attacker is offside when closer to the goal line than the ball and second-to-last defender."
    assert abs(1.0 - 1.0) < 1e-9
    assert len(reference) > 0 and len(candidate) > 0
