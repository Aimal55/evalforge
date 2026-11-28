import uuid
from datetime import datetime, timezone
from typing import Any

from .evaluators import (
    BaseEvaluator,
    ExactMatchEvaluator,
    KeywordCoverageEvaluator,
    RequiredFieldEvaluator,
)
from .schemas import EvaluationCase, EvaluationResult, EvaluationRun


class EvaluationRunner:
    def __init__(self, evaluators: list[BaseEvaluator] | None = None) -> None:
        self.evaluators = evaluators or [
            ExactMatchEvaluator(),
            KeywordCoverageEvaluator(),
            RequiredFieldEvaluator(),
        ]

    def run(
        self,
        cases: list[EvaluationCase],
        predictions: dict[str, Any],
        *,
        experiment_name: str,
        dataset_path: str,
    ) -> EvaluationRun:
        if not cases:
            raise ValueError("Cannot run an evaluation with no cases")

        results: list[EvaluationResult] = []
        aggregate_totals = {evaluator.name: 0.0 for evaluator in self.evaluators}

        for case in cases:
            if case.id not in predictions:
                raise ValueError(f"Missing prediction for case '{case.id}'")

            answer = predictions[case.id]
            metric_scores = [evaluator.evaluate(answer, case) for evaluator in self.evaluators]
            for metric in metric_scores:
                aggregate_totals[metric.name] += metric.score

            failures = [metric.name for metric in metric_scores if not metric.passed]
            results.append(
                EvaluationResult(
                    case_id=case.id,
                    answer=answer,
                    metric_scores=metric_scores,
                    passed=not failures,
                    failures=failures,
                )
            )

        aggregate_metrics = {
            name: round(total / len(cases), 6)
            for name, total in aggregate_totals.items()
        }
        passed_count = sum(result.passed for result in results)
        failure_ids = [result.case_id for result in results if not result.passed]

        return EvaluationRun(
            id=str(uuid.uuid4()),
            experiment_name=experiment_name,
            dataset_path=dataset_path,
            status="completed",
            aggregate_metrics=aggregate_metrics,
            pass_rate=round(passed_count / len(cases), 6),
            results=results,
            failure_case_ids=failure_ids,
            created_at=datetime.now(timezone.utc),
        )
