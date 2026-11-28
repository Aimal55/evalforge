import json
from pathlib import Path

from pydantic import ValidationError

from .schemas import EvaluationCase


class DatasetValidationError(ValueError):
    pass


def load_jsonl_dataset(path: str | Path) -> list[EvaluationCase]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetValidationError(f"Dataset not found: {dataset_path}")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"Invalid JSON in {dataset_path} at line {line_number}: {exc.msg}"
                ) from exc
            try:
                case = EvaluationCase.model_validate(raw)
            except ValidationError as exc:
                raise DatasetValidationError(
                    f"Invalid dataset row in {dataset_path} at line {line_number}: {exc}"
                ) from exc
            if case.id in seen_ids:
                raise DatasetValidationError(f"Duplicate case id '{case.id}' in {dataset_path}")
            seen_ids.add(case.id)
            cases.append(case)

    if not cases:
        raise DatasetValidationError(f"Dataset is empty: {dataset_path}")
    return cases
