from pathlib import Path

import pytest

from evalforge.core.dataset_loader import DatasetValidationError, load_jsonl_dataset


def test_loads_real_customer_support_dataset():
    cases = load_jsonl_dataset("data/customer_support.jsonl")
    assert len(cases) == 6
    assert cases[0].id == "cs-001"


def test_rejects_duplicate_ids(tmp_path: Path):
    dataset = tmp_path / "duplicate.jsonl"
    dataset.write_text(
        '{"id":"same","prompt":"A","reference_answer":"B"}\n'
        '{"id":"same","prompt":"C","reference_answer":"D"}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError, match="Duplicate case id"):
        load_jsonl_dataset(dataset)


def test_rejects_invalid_jsonl_row(tmp_path: Path):
    dataset = tmp_path / "invalid.jsonl"
    dataset.write_text('{"id":"bad"}\n', encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Invalid dataset row"):
        load_jsonl_dataset(dataset)


def test_rejects_missing_dataset(tmp_path: Path):
    with pytest.raises(DatasetValidationError, match="Dataset not found"):
        load_jsonl_dataset(tmp_path / "missing.jsonl")
