import csv
import io
import json
import os
from typing import Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from ..config import APP_NAME, DATABASE_PATH, BASE_DIR
from ..core.dataset_loader import DatasetValidationError, load_jsonl_dataset
from ..core.experiment_runner import start_experiment
from ..core.runner import EvaluationRunner
from ..core.schemas import (
    CaseResult,
    Dataset,
    DatasetCreate,
    ExperimentComparison,
    ExperimentRequest,
    ExperimentRun,
    ExecuteEvaluationRequest,
    EvaluationRun,
    ImportPreview,
    ImportResult,
    ImportRowError,
    RunSummary,
    TestCase,
    TestCaseCreate,
    TestCaseUpdate,
    LangSmithSettingsRequest,
    ObservabilityStatus,
    SecretSaveRequest,
)
from ..storage.sqlite import SQLiteStore
from ..storage.credentials import CredentialStore, CredentialStoreError


store = SQLiteStore(DATABASE_PATH)
credential_store = CredentialStore(BASE_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        saved = credential_store.load()
        _apply_langsmith_settings(saved)
    except CredentialStoreError:
        pass
    yield


app = FastAPI(title=APP_NAME, version="0.2.0", lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/evaluations/run", response_model=EvaluationRun, status_code=201)
def execute_evaluation(request: ExecuteEvaluationRequest) -> EvaluationRun:
    try:
        cases = load_jsonl_dataset(request.dataset_path)
        run = EvaluationRunner().run(
            cases,
            request.predictions,
            experiment_name=request.experiment_name,
            dataset_path=request.dataset_path,
        )
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    store.save_run(run)
    return run


@app.get("/runs", response_model=list[RunSummary])
def list_runs() -> list[RunSummary]:
    return store.list_runs()


@app.get("/runs/{run_id}", response_model=EvaluationRun)
def get_run(run_id: str) -> EvaluationRun:
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    return run


def _dataset_or_404(dataset_id: str) -> Dataset:
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return dataset


def _read_import_rows(raw: bytes, filename: str) -> tuple[str, list[dict]]:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="File must contain UTF-8 text") from exc

    if suffix == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise HTTPException(status_code=400, detail="CSV file has no header row")
        if "question" not in reader.fieldnames:
            raise HTTPException(status_code=400, detail="CSV must include a question column")
        rows = []
        for row in reader:
            normalized = dict(row)
            metadata = normalized.get("metadata")
            if isinstance(metadata, str):
                if metadata.strip():
                    try:
                        normalized["metadata"] = json.loads(metadata)
                    except json.JSONDecodeError:
                        normalized["metadata"] = "__invalid_json__"
                else:
                    normalized["metadata"] = {}
            rows.append(normalized)
        return "csv", rows

    if suffix == "jsonl":
        rows = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON on line {line_number}: {exc.msg}")
            if not isinstance(row, dict):
                raise HTTPException(status_code=400, detail=f"Row {line_number} must be a JSON object")
            rows.append(row)
        return "jsonl", rows

    raise HTTPException(status_code=400, detail="Only .csv and .jsonl files are supported")


def _parse_preview(filename: str, raw: bytes) -> ImportPreview:
    import_format, rows = _read_import_rows(raw, filename)
    valid: list[TestCaseCreate] = []
    errors: list[ImportRowError] = []
    seen_ids: set[str] = set()

    for index, row in enumerate(rows, start=1):
        row_errors: list[str] = []
        if row.get("metadata") == "__invalid_json__":
            row_errors.append("metadata must be a valid JSON object")
            clean_row = dict(row)
            clean_row["metadata"] = {}
        else:
            clean_row = row
        try:
            parsed = TestCaseCreate.model_validate(clean_row)
            if parsed.id:
                if parsed.id in seen_ids:
                    row_errors.append(f"Duplicate id '{parsed.id}' in this import")
                seen_ids.add(parsed.id)
        except ValidationError as exc:
            row_errors.extend(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in exc.errors()
            )
            parsed = None
        if row_errors:
            errors.append(ImportRowError(row=index, errors=row_errors))
        elif parsed is not None:
            valid.append(parsed)

    return ImportPreview(
        filename=filename,
        format=import_format,
        total_rows=len(rows),
        valid_rows=len(valid),
        invalid_rows=len(errors),
        rows=valid,
        errors=errors,
    )


@app.get("/api/v1/datasets", response_model=list[Dataset])
def list_datasets() -> list[Dataset]:
    return store.list_datasets()


@app.post("/api/v1/datasets", response_model=Dataset, status_code=201)
def create_dataset(payload: DatasetCreate) -> Dataset:
    return store.create_dataset(payload)


@app.get("/api/v1/datasets/{dataset_id}", response_model=Dataset)
def get_dataset(dataset_id: str) -> Dataset:
    return _dataset_or_404(dataset_id)


@app.delete("/api/v1/datasets/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: str) -> None:
    _dataset_or_404(dataset_id)
    store.delete_dataset(dataset_id)


@app.get("/api/v1/datasets/{dataset_id}/cases", response_model=list[TestCase])
def list_test_cases(dataset_id: str) -> list[TestCase]:
    _dataset_or_404(dataset_id)
    return store.list_test_cases(dataset_id)


@app.post("/api/v1/datasets/{dataset_id}/cases", response_model=TestCase, status_code=201)
def create_test_case(dataset_id: str, payload: TestCaseCreate) -> TestCase:
    _dataset_or_404(dataset_id)
    try:
        return store.create_test_case(dataset_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.put("/api/v1/datasets/{dataset_id}/cases/{case_id}", response_model=TestCase)
def update_test_case(dataset_id: str, case_id: str, payload: TestCaseUpdate) -> TestCase:
    _dataset_or_404(dataset_id)
    test_case = store.update_test_case(dataset_id, case_id, payload)
    if test_case is None:
        raise HTTPException(status_code=404, detail="Test case not found")
    return test_case


@app.delete("/api/v1/datasets/{dataset_id}/cases/{case_id}", status_code=204)
def delete_test_case(dataset_id: str, case_id: str) -> None:
    _dataset_or_404(dataset_id)
    if not store.delete_test_case(dataset_id, case_id):
        raise HTTPException(status_code=404, detail="Test case not found")


@app.post("/api/v1/datasets/import/preview", response_model=ImportPreview)
async def preview_import(file: UploadFile = File(...)) -> ImportPreview:
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Import file exceeds 10 MB")
    return _parse_preview(file.filename or "upload", raw)


@app.post("/api/v1/datasets/{dataset_id}/import", response_model=ImportResult)
async def import_test_cases(dataset_id: str, file: UploadFile = File(...)) -> ImportResult:
    _dataset_or_404(dataset_id)
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Import file exceeds 10 MB")
    preview = _parse_preview(file.filename or "upload", raw)
    imported = 0
    skipped = preview.invalid_rows
    import_errors = list(preview.errors)
    for row in preview.rows:
        try:
            store.create_test_case(dataset_id, row)
            imported += 1
        except ValueError:
            skipped += 1
            import_errors.append(ImportRowError(row=imported + skipped, errors=["Duplicate test case id"]))
    return ImportResult(imported=imported, skipped=skipped, errors=import_errors)


@app.post("/api/v1/datasets/load-sample", response_model=Dataset, status_code=201)
def load_sample_dataset() -> Dataset:
    existing = [item for item in store.list_datasets() if item.name == "Sample RAG Dataset"]
    if existing:
        return existing[0]
    dataset = store.create_dataset(DatasetCreate(
        name="Sample RAG Dataset",
        description="A clearly labelled offline RAG sample with questions, reference answers, and supporting context.",
    ))
    sample_cases = [
        TestCaseCreate(id="rag-001", question="What is EvalForge?", expected_answer="EvalForge is a local workbench for evaluating LLM applications.", context="EvalForge is a modular platform used to evaluate language model and RAG outputs with datasets and deterministic metrics.", metadata={"category": "product", "source": "EvalForge documentation"}),
        TestCaseCreate(id="rag-002", question="When does EvalForge run with no API key?", expected_answer="Phase 1 can run offline with supplied predictions and deterministic metrics.", context="The Phase 1 offline mode uses supplied predictions and does not call an LLM or require API keys.", metadata={"category": "setup", "source": "EvalForge README"}),
        TestCaseCreate(id="rag-003", question="How is Dataset Lab data stored?", expected_answer="Dataset Lab stores datasets and test cases in SQLite.", context="Dataset Lab persists test cases in SQLite tables linked to datasets by a foreign-key relationship.", metadata={"category": "storage", "source": "EvalForge design"}),
    ]
    for case in sample_cases:
        store.create_test_case(dataset.id, case)
    return store.get_dataset(dataset.id)  # type: ignore[return-value]


@app.post("/api/v1/experiments", response_model=ExperimentRun, status_code=202)
def start_experiment_run(payload: ExperimentRequest) -> ExperimentRun:
    try:
        run = store.create_experiment(payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    start_experiment(store, run.id)
    return run


@app.get("/api/v1/experiments", response_model=list[ExperimentRun])
def list_experiments() -> list[ExperimentRun]:
    return store.list_experiments()


@app.get("/api/v1/experiments/{run_id}", response_model=ExperimentRun)
def get_experiment(run_id: str) -> ExperimentRun:
    run = store.get_experiment(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Experiment run not found")
    return run


@app.get("/api/v1/experiments/{run_id}/results", response_model=list[CaseResult])
def get_experiment_results(run_id: str, status: str | None = None, search: str | None = None) -> list[CaseResult]:
    if store.get_experiment(run_id) is None:
        raise HTTPException(status_code=404, detail="Experiment run not found")
    if status and status not in {"completed", "failed"}:
        raise HTTPException(status_code=400, detail="status must be completed or failed")
    return store.list_case_results(run_id, status=status, search=search)


@app.get("/api/v1/experiments/{run_id}/results/{case_id}", response_model=CaseResult)
def get_experiment_case(run_id: str, case_id: str) -> CaseResult:
    result = store.get_case_result(run_id, case_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Case result not found")
    return result


@app.post("/api/v1/experiments/{run_id}/retry", response_model=ExperimentRun)
def retry_experiment(run_id: str) -> ExperimentRun:
    run = store.get_experiment(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Experiment run not found")
    store.retry_failed_cases(run_id)
    store.update_experiment_status(run_id, "queued", progress=0, failed_cases=0,
                                  completed_cases=0, pass_rate=None,
                                  aggregate_metrics={})
    start_experiment(store, run_id)
    return store.get_experiment(run_id)  # type: ignore[return-value]


@app.post("/api/v1/experiments/compare", response_model=ExperimentComparison)
def compare_experiments(run_ids: list[str]) -> ExperimentComparison:
    if len(run_ids) < 2:
        raise HTTPException(status_code=400, detail="Select at least two experiment runs")
    runs = []
    dataset_id = None
    for run_id in run_ids:
        run = store.get_experiment(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Experiment run not found: {run_id}")
        if dataset_id and dataset_id != run.dataset_id:
            raise HTTPException(status_code=400, detail="Comparison runs must use the same dataset")
        dataset_id = run.dataset_id
        runs.append(run.model_dump())

    metric_names = sorted({name for run in runs for name in run["aggregate_metrics"]})
    metric_deltas: dict[str, dict[str, float]] = {}
    regressions: list[dict[str, Any]] = []
    baseline = runs[0]
    for metric in metric_names:
        baseline_score = baseline["aggregate_metrics"].get(metric)
        deltas: dict[str, float] = {}
        for run in runs:
            score = run["aggregate_metrics"].get(metric)
            if baseline_score is not None and score is not None:
                delta = round(score - baseline_score, 6)
                deltas[run["id"]] = delta
                if run is not baseline and delta < 0:
                    regressions.append({"run_id": run["id"], "metric": metric, "delta": delta,
                                        "baseline_run_id": baseline["id"]})
        metric_deltas[metric] = deltas
    return ExperimentComparison(dataset_id=dataset_id or "", runs=runs,
                                metric_deltas=metric_deltas, regressions=regressions)


@app.get("/api/v1/experiments/{run_id}/export")
def export_experiment(run_id: str, format: str = "json") -> Response:
    run = store.get_experiment(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Experiment run not found")
    results = store.list_case_results(run_id)
    payload = {"experiment": run.model_dump(mode="json"), "results": [item.model_dump(mode="json") for item in results]}
    if format.lower() == "json":
        return Response(content=json.dumps(payload, indent=2, default=str), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="experiment-{run_id}.json"'})
    if format.lower() == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["run_id", "case_id", "question", "reference_answer", "context", "actual_answer", "status", "error", "metric_scores", "latency_ms"])
        for item in results:
            writer.writerow([run_id, item.case_id, item.question, item.reference_answer or "", item.context or "",
                             item.actual_answer or "", item.status, item.error or "",
                             json.dumps(item.metric_scores), item.latency_ms or ""])
        return Response(content=output.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="experiment-{run_id}.csv"'})
    raise HTTPException(status_code=400, detail="format must be json or csv")


def _mask_secret(value: str) -> str:
    cleaned = value.strip()
    return "••••••••" if len(cleaned) <= 8 else f"••••••••{cleaned[-4:]}"


def _gemini_key() -> str | None:
    try:
        stored = credential_store.load()
        if stored.get("gemini_api_key"):
            return str(stored["gemini_api_key"])
    except CredentialStoreError:
        raise
    from ..config import GEMINI_API_KEY
    return GEMINI_API_KEY


@app.get("/api/v1/settings/provider")
def provider_settings() -> dict:
    from ..config import GEMINI_MODEL, GEMINI_JUDGE_MODEL
    try:
        values = credential_store.load()
    except CredentialStoreError:
        values = {}
    env_key = values.get("gemini_api_key") or None
    if env_key is None:
        from ..config import GEMINI_API_KEY
        env_key = GEMINI_API_KEY
    return {
        "provider": "google_gemini",
        "configured": bool(env_key),
        "source": "secure_store" if values.get("gemini_api_key") else ("environment" if env_key else "not_configured"),
        "masked": _mask_secret(env_key) if env_key else None,
        "connection_status": values.get("gemini_connection_status", "not_tested"),
        "default_candidate_model": GEMINI_MODEL,
        "default_judge_model": GEMINI_JUDGE_MODEL,
        "supported_models": [
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
            "gemini-4-argon",
            "gemini-4-carbon",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
        ],
    }


@app.post("/api/v1/settings/provider/gemini")
def save_gemini_key(payload: SecretSaveRequest) -> dict:
    try:
        credential_store.update({"gemini_api_key": payload.value, "gemini_connection_status": "not_tested"})
    except CredentialStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return provider_settings()


@app.post("/api/v1/settings/provider/gemini/test")
def test_gemini_connection() -> dict:
    try:
        key = _gemini_key()
        if not key:
            raise HTTPException(status_code=400, detail="Gemini API key is not configured")
        from ..providers.gemini import GeminiProvider, GeminiProviderError
        provider = GeminiProvider(api_key=key, model="gemini-3.5-flash")
        try:
            text, metadata = provider.generate_text("Reply with exactly: EvalForge connection successful")
            if not text:
                raise GeminiProviderError("Gemini returned an empty response", "invalid_response")
            credential_store.update({"gemini_connection_status": "connection_successful"})
            return {"status": "connection_successful", "message": "Gemini connection successful", "model": metadata.get("model")}
        except GeminiProviderError as exc:
            credential_store.update({"gemini_connection_status": "connection_failed"})
            return {"status": "connection_failed", "message": exc.category, "category": exc.category}
    except CredentialStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.delete("/api/v1/settings/provider/gemini")
def remove_gemini_key() -> dict:
    try:
        credential_store.remove(["gemini_api_key", "gemini_connection_status"])
    except CredentialStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return provider_settings()


@app.get("/api/v1/settings/observability", response_model=ObservabilityStatus)
def observability_settings() -> ObservabilityStatus:
    try:
        values = credential_store.load()
    except CredentialStoreError:
        values = {}
    key = values.get("langsmith_api_key")
    enabled = bool(values.get("langsmith_enabled", False))
    return ObservabilityStatus(
        enabled=enabled,
        configured=bool(enabled and key),
        masked=_mask_secret(str(key)) if key else None,
        project=str(values.get("langsmith_project", "evalforge")),
        endpoint=values.get("langsmith_endpoint"),
        connection_status=str(values.get("langsmith_connection_status", "not_tested")),
        privacy_notice="When enabled, LangChain may transmit prompts, answers, context, metadata, timing, token usage, and evaluation results to the configured LangSmith service.",
    )


def _apply_langsmith_settings(values: dict) -> None:
    enabled = bool(values.get("langsmith_enabled", False))
    key = values.get("langsmith_api_key")
    project = str(values.get("langsmith_project", "evalforge"))
    endpoint = values.get("langsmith_endpoint")
    for name in ("LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT", "LANGCHAIN_ENDPOINT"):
        os.environ.pop(name, None)
    if enabled and key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = str(key)
        os.environ["LANGCHAIN_PROJECT"] = project
        if endpoint:
            os.environ["LANGCHAIN_ENDPOINT"] = str(endpoint)


@app.post("/api/v1/settings/observability/langsmith", response_model=ObservabilityStatus)
def save_langsmith(payload: LangSmithSettingsRequest) -> ObservabilityStatus:
    try:
        changes: dict[str, Any] = {
            "langsmith_enabled": payload.enabled,
            "langsmith_project": payload.project,
            "langsmith_endpoint": payload.endpoint,
            "langsmith_connection_status": "not_tested" 
        }
        if payload.api_key:
            cleaned = payload.api_key.strip()
            if len(cleaned) < 8:
                raise HTTPException(status_code=400, detail="LangSmith API key is too short")
            changes["langsmith_api_key"] = cleaned
        credential_store.update(changes)
        _apply_langsmith_settings(credential_store.load())
    except CredentialStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return observability_settings()


@app.post("/api/v1/settings/observability/langsmith/test")
def test_langsmith_connection() -> dict:
    try:
        values = credential_store.load()
        if not values.get("langsmith_enabled"):
            raise HTTPException(status_code=400, detail="Enable LangSmith before testing the connection")
        key = values.get("langsmith_api_key")
        if not key:
            raise HTTPException(status_code=400, detail="LangSmith API key is not configured")
        _apply_langsmith_settings(values)
        from langsmith import Client
        client = Client(api_key=str(key), api_url=values.get("langsmith_endpoint") or None)
        list(client.list_projects(limit=1))
        credential_store.update({"langsmith_connection_status": "connection_successful"})
        return {"status": "connection_successful", "message": "LangSmith client initialized successfully"}
    except HTTPException:
        raise
    except CredentialStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        credential_store.update({"langsmith_connection_status": "connection_failed"})
        return {"status": "connection_failed", "message": "LangSmith connection could not be verified"}


@app.delete("/api/v1/settings/observability/langsmith")
def remove_langsmith_key() -> ObservabilityStatus:
    try:
        credential_store.remove(["langsmith_api_key", "langsmith_connection_status"])
        _apply_langsmith_settings(credential_store.load())
    except CredentialStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return observability_settings()


@app.post("/datasets/", response_model=Dataset)
def legacy_create_dataset(payload: DatasetCreate) -> Dataset:
    return store.create_dataset(payload)


@app.get("/datasets/{dataset_id}", response_model=Dataset)
def legacy_get_dataset(dataset_id: str) -> Dataset:
    return _dataset_or_404(dataset_id)
