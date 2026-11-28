import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.schemas import (
    CaseResult,
    Dataset,
    DatasetCreate,
    EvaluationRun,
    ExperimentRequest,
    ExperimentRun,
    RunSummary,
    TestCase,
    TestCaseCreate,
    TestCaseUpdate,
)


class SQLiteStore:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    id TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    dataset_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    aggregate_metrics TEXT NOT NULL,
                    pass_rate REAL NOT NULL,
                    results TEXT NOT NULL,
                    failure_case_ids TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS test_cases (
                    id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    expected_answer TEXT,
                    context TEXT,
                    actual_answer TEXT,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(dataset_id, id),
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_test_cases_dataset_id ON test_cases(dataset_id)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    total_cases INTEGER NOT NULL DEFAULT 0,
                    completed_cases INTEGER NOT NULL DEFAULT 0,
                    failed_cases INTEGER NOT NULL DEFAULT 0,
                    passed_cases INTEGER NOT NULL DEFAULT 0,
                    aggregate_metrics TEXT NOT NULL DEFAULT '{}',
                    pass_rate REAL,
                    configuration TEXT NOT NULL,
                    error TEXT,
                    trace_id TEXT,
                    trace_url TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_case_results (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    reference_answer TEXT,
                    context TEXT,
                    actual_answer TEXT,
                    metric_scores TEXT NOT NULL DEFAULT '[]',
                    judge_summary TEXT,
                    status TEXT NOT NULL,
                    error TEXT,
                    failure_category TEXT,
                    latency_ms REAL,
                    token_usage TEXT NOT NULL DEFAULT '{}',
                    model TEXT,
                    prompt TEXT,
                    trace_id TEXT,
                    trace_url TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES experiment_runs(id) ON DELETE CASCADE,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE,
                    UNIQUE(run_id, case_id)
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_experiment_runs_dataset ON experiment_runs(dataset_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_case_results_run ON evaluation_case_results(run_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_case_results_status ON evaluation_case_results(status)")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_dataset(self, payload: DatasetCreate) -> Dataset:
        dataset_id = str(uuid.uuid4())
        now = self._now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO datasets (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (dataset_id, payload.name, payload.description, now, now),
            )
        return self.get_dataset(dataset_id)  # type: ignore[return-value]

    def list_datasets(self) -> list[Dataset]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT d.*, COUNT(t.id) AS case_count
                FROM datasets d
                LEFT JOIN test_cases t ON t.dataset_id = d.id
                GROUP BY d.id
                ORDER BY d.updated_at DESC
                """
            ).fetchall()
        return [self._row_to_dataset(row) for row in rows]

    def get_dataset(self, dataset_id: str) -> Dataset | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT d.*, COUNT(t.id) AS case_count
                FROM datasets d
                LEFT JOIN test_cases t ON t.dataset_id = d.id
                WHERE d.id = ?
                GROUP BY d.id
                """,
                (dataset_id,),
            ).fetchone()
        return self._row_to_dataset(row) if row else None

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return cursor.rowcount > 0

    def list_test_cases(self, dataset_id: str) -> list[TestCase]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM test_cases WHERE dataset_id = ? ORDER BY created_at ASC",
                (dataset_id,),
            ).fetchall()
        return [self._row_to_test_case(row) for row in rows]

    def create_test_case(self, dataset_id: str, payload: TestCaseCreate) -> TestCase:
        case_id = payload.id.strip() if payload.id else str(uuid.uuid4())
        now = self._now()
        with self._connect() as connection:
            try:
                connection.execute(
                    """
                    INSERT INTO test_cases
                    (id, dataset_id, question, expected_answer, context, actual_answer, metadata, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (case_id, dataset_id, payload.question, payload.expected_answer,
                     payload.context, payload.actual_answer, json.dumps(payload.metadata), now, now),
                )
                connection.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (now, dataset_id))
            except sqlite3.IntegrityError as exc:
                raise ValueError("A test case with this id already exists in the dataset") from exc
        return self.get_test_case(dataset_id, case_id)  # type: ignore[return-value]

    def get_test_case(self, dataset_id: str, case_id: str) -> TestCase | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM test_cases WHERE dataset_id = ? AND id = ?",
                (dataset_id, case_id),
            ).fetchone()
        return self._row_to_test_case(row) if row else None

    def update_test_case(self, dataset_id: str, case_id: str, payload: TestCaseUpdate) -> TestCase | None:
        now = self._now()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE test_cases
                SET question = ?, expected_answer = ?, context = ?, actual_answer = ?, metadata = ?, updated_at = ?
                WHERE dataset_id = ? AND id = ?
                """,
                (payload.question, payload.expected_answer, payload.context, payload.actual_answer,
                 json.dumps(payload.metadata), now, dataset_id, case_id),
            )
            if cursor.rowcount:
                connection.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (now, dataset_id))
        return self.get_test_case(dataset_id, case_id)

    def delete_test_case(self, dataset_id: str, case_id: str) -> bool:
        now = self._now()
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM test_cases WHERE dataset_id = ? AND id = ?",
                (dataset_id, case_id),
            )
            if cursor.rowcount:
                connection.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (now, dataset_id))
            return cursor.rowcount > 0

    @staticmethod
    def _row_to_dataset(row: sqlite3.Row) -> Dataset:
        return Dataset.model_validate({
            "id": row["id"], "name": row["name"], "description": row["description"],
            "case_count": row["case_count"] if "case_count" in row.keys() else 0,
            "created_at": row["created_at"], "updated_at": row["updated_at"],
        })

    @staticmethod
    def _row_to_test_case(row: sqlite3.Row) -> TestCase:
        return TestCase.model_validate({
            "id": row["id"], "question": row["question"],
            "expected_answer": row["expected_answer"], "context": row["context"],
            "actual_answer": row["actual_answer"], "metadata": json.loads(row["metadata"]),
            "created_at": row["created_at"], "updated_at": row["updated_at"],
        })

    def create_experiment(self, payload: ExperimentRequest) -> ExperimentRun:
        run_id = str(uuid.uuid4())
        now = self._now()
        dataset = self.get_dataset(payload.dataset_id)
        if dataset is None:
            raise ValueError("Dataset not found")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO experiment_runs
                (id, name, dataset_id, mode, status, progress, total_cases,
                 completed_cases, failed_cases, passed_cases, aggregate_metrics,
                 pass_rate, configuration, created_at)
                VALUES (?, ?, ?, ?, 'queued', 0, ?, 0, 0, 0, '{}', NULL, ?, ?)
                """,
                (run_id, payload.name, payload.dataset_id, payload.mode, dataset.case_count,
                 json.dumps(payload.model_dump()), now),
            )
        return self.get_experiment(run_id)  # type: ignore[return-value]

    def get_experiment(self, run_id: str) -> ExperimentRun | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT r.*, d.name AS dataset_name FROM experiment_runs r JOIN datasets d ON d.id = r.dataset_id WHERE r.id = ?",
                (run_id,),
            ).fetchone()
        return self._row_to_experiment(row) if row else None

    def list_experiments(self) -> list[ExperimentRun]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT r.*, d.name AS dataset_name FROM experiment_runs r JOIN datasets d ON d.id = r.dataset_id ORDER BY r.created_at DESC"
            ).fetchall()
        return [self._row_to_experiment(row) for row in rows]

    def update_experiment_status(self, run_id: str, status: str, *, progress: int | None = None,
                                completed_cases: int | None = None, failed_cases: int | None = None,
                                passed_cases: int | None = None, aggregate_metrics: dict[str, float] | None = None,
                                pass_rate: float | None = None, error: str | None = None,
                                started: bool = False, completed: bool = False) -> None:
        now = self._now()
        fields = ["status = ?"]
        values: list[Any] = [status]
        for column, value in (("progress", progress), ("completed_cases", completed_cases),
                              ("failed_cases", failed_cases), ("passed_cases", passed_cases)):
            if value is not None:
                fields.append(f"{column} = ?")
                values.append(value)
        if aggregate_metrics is not None:
            fields.append("aggregate_metrics = ?")
            values.append(json.dumps(aggregate_metrics))
        if pass_rate is not None:
            fields.append("pass_rate = ?")
            values.append(pass_rate)
        if error is not None:
            fields.append("error = ?")
            values.append(error)
        if started:
            fields.append("started_at = ?")
            values.append(now)
        if completed:
            fields.append("completed_at = ?")
            values.append(now)
        values.append(run_id)
        with self._connect() as connection:
            connection.execute(f"UPDATE experiment_runs SET {', '.join(fields)} WHERE id = ?", tuple(values))

    def upsert_case_result(self, payload: dict[str, Any]) -> CaseResult:
        now = payload.get("created_at") or self._now()
        result_id = str(uuid.uuid4())
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_case_results
                (id, run_id, dataset_id, case_id, question, reference_answer, context,
                 actual_answer, metric_scores, judge_summary, status, error,
                 failure_category, latency_ms, token_usage, model, prompt,
                 trace_id, trace_url, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, case_id) DO UPDATE SET
                 actual_answer=excluded.actual_answer, metric_scores=excluded.metric_scores,
                 judge_summary=excluded.judge_summary, status=excluded.status,
                 error=excluded.error, failure_category=excluded.failure_category,
                 latency_ms=excluded.latency_ms, token_usage=excluded.token_usage,
                 model=excluded.model, prompt=excluded.prompt, trace_id=excluded.trace_id,
                 trace_url=excluded.trace_url, created_at=excluded.created_at
                """,
                (result_id, payload["run_id"], payload["dataset_id"], payload["case_id"],
                 payload["question"], payload.get("reference_answer"), payload.get("context"),
                 payload.get("actual_answer"), json.dumps(payload.get("metric_scores", [])),
                 payload.get("judge_summary"), payload["status"], payload.get("error"),
                 payload.get("failure_category"), payload.get("latency_ms"),
                 json.dumps(payload.get("token_usage", {})), payload.get("model"),
                 payload.get("prompt"), payload.get("trace_id"), payload.get("trace_url"), now),
            )
        return self.get_case_result(payload["run_id"], payload["case_id"])  # type: ignore[return-value]

    def list_case_results(self, run_id: str, status: str | None = None, search: str | None = None) -> list[CaseResult]:
        clauses = ["run_id = ?"]
        values: list[Any] = [run_id]
        if status:
            clauses.append("status = ?")
            values.append(status)
        if search:
            clauses.append("(question LIKE ? OR case_id LIKE ? OR actual_answer LIKE ?)")
            term = f"%{search}%"
            values.extend([term, term, term])
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM evaluation_case_results WHERE {' AND '.join(clauses)} ORDER BY created_at ASC", tuple(values)
            ).fetchall()
        return [self._row_to_case_result(row) for row in rows]

    def get_case_result(self, run_id: str, case_id: str) -> CaseResult | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM evaluation_case_results WHERE run_id = ? AND case_id = ?", (run_id, case_id)
            ).fetchone()
        return self._row_to_case_result(row) if row else None

    def retry_failed_cases(self, run_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM evaluation_case_results WHERE run_id = ? AND status = 'failed'", (run_id,) 
            )
            return cursor.rowcount >= 0

    @staticmethod
    def _row_to_experiment(row: sqlite3.Row) -> ExperimentRun:
        return ExperimentRun.model_validate({
            "id": row["id"], "name": row["name"], "dataset_id": row["dataset_id"],
            "dataset_name": row["dataset_name"], "mode": row["mode"], "status": row["status"],
            "progress": row["progress"], "total_cases": row["total_cases"],
            "completed_cases": row["completed_cases"], "failed_cases": row["failed_cases"],
            "passed_cases": row["passed_cases"], "aggregate_metrics": json.loads(row["aggregate_metrics"]),
            "pass_rate": row["pass_rate"], "configuration": json.loads(row["configuration"]),
            "error": row["error"], "trace_id": row["trace_id"], "trace_url": row["trace_url"],
            "created_at": row["created_at"], "started_at": row["started_at"], "completed_at": row["completed_at"],
        })

    @staticmethod
    def _row_to_case_result(row: sqlite3.Row) -> CaseResult:
        return CaseResult.model_validate({
            "id": row["id"], "run_id": row["run_id"], "dataset_id": row["dataset_id"],
            "case_id": row["case_id"], "question": row["question"],
            "reference_answer": row["reference_answer"], "context": row["context"],
            "actual_answer": row["actual_answer"], "metric_scores": json.loads(row["metric_scores"]),
            "judge_summary": row["judge_summary"], "status": row["status"], "error": row["error"],
            "failure_category": row["failure_category"], "latency_ms": row["latency_ms"],
            "token_usage": json.loads(row["token_usage"]), "model": row["model"],
            "prompt": row["prompt"], "trace_id": row["trace_id"], "trace_url": row["trace_url"],
            "created_at": row["created_at"],
        })

    def save_run(self, run: EvaluationRun) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_runs
                (id, experiment_name, dataset_path, status, aggregate_metrics,
                 pass_rate, results, failure_case_ids, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id,
                    run.experiment_name,
                    run.dataset_path,
                    run.status,
                    json.dumps(run.aggregate_metrics),
                    run.pass_rate,
                    run.model_dump_json(include={"results"}),
                    json.dumps(run.failure_case_ids),
                    run.created_at.isoformat(),
                ),
            )

    def list_runs(self) -> list[RunSummary]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM evaluation_runs ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_summary(row) for row in rows]

    def get_run(self, run_id: str) -> EvaluationRun | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM evaluation_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None

        results_payload = json.loads(row["results"])
        return EvaluationRun.model_validate(
            {
                "id": row["id"],
                "experiment_name": row["experiment_name"],
                "dataset_path": row["dataset_path"],
                "status": row["status"],
                "aggregate_metrics": json.loads(row["aggregate_metrics"]),
                "pass_rate": row["pass_rate"],
                "results": results_payload["results"],
                "failure_case_ids": json.loads(row["failure_case_ids"]),
                "created_at": row["created_at"],
            }
        )

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> RunSummary:
        return RunSummary.model_validate(
            {
                "id": row["id"],
                "experiment_name": row["experiment_name"],
                "dataset_path": row["dataset_path"],
                "status": row["status"],
                "pass_rate": row["pass_rate"],
                "aggregate_metrics": json.loads(row["aggregate_metrics"]),
                "failure_case_ids": json.loads(row["failure_case_ids"]),
                "created_at": row["created_at"],
            }
        )
