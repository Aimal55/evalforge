import json
from abc import ABC, abstractmethod
from typing import Any

from .schemas import MetricScore


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


class BaseEvaluator(ABC):
    name: str

    @abstractmethod
    def evaluate(self, answer: Any, case: Any) -> MetricScore:
        pass


class ExactMatchEvaluator(BaseEvaluator):
    name = "exact_match"

    def evaluate(self, answer: Any, case: Any) -> MetricScore:
        actual = answer if isinstance(answer, str) else str(answer)
        matched = normalize_text(actual) == normalize_text(case.reference_answer)
        return MetricScore(
            name=self.name,
            score=1.0 if matched else 0.0,
            passed=matched,
            details={"normalized_match": matched},
        )


class KeywordCoverageEvaluator(BaseEvaluator):
    name = "keyword_coverage"

    def evaluate(self, answer: Any, case: Any) -> MetricScore:
        actual = answer if isinstance(answer, str) else json.dumps(answer, sort_keys=True)
        actual_normalized = normalize_text(actual)
        keywords = [normalize_text(keyword) for keyword in case.required_keywords]
        matched = [keyword for keyword in keywords if keyword in actual_normalized]
        score = len(matched) / len(keywords) if keywords else 1.0
        return MetricScore(
            name=self.name,
            score=score,
            passed=bool(keywords) and score == 1.0 if keywords else True,
            details={"matched": matched, "missing": [k for k in keywords if k not in matched]},
        )


class RequiredFieldEvaluator(BaseEvaluator):
    name = "required_fields"

    def evaluate(self, answer: Any, case: Any) -> MetricScore:
        if isinstance(answer, str):
            try:
                parsed = json.loads(answer)
            except json.JSONDecodeError:
                parsed = None
        else:
            parsed = answer

        fields: dict[str, Any]
        if isinstance(parsed, dict):
            fields = parsed
        else:
            fields = {}

        present = [field for field in case.required_fields if field in fields]
        missing = [field for field in case.required_fields if field not in fields]
        score = len(present) / len(case.required_fields) if case.required_fields else 1.0
        return MetricScore(
            name=self.name,
            score=score,
            passed=not missing,
            details={"present": present, "missing": missing},
        )
