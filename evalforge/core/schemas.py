from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    required_keywords: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("required_keywords", "required_fields")
    @classmethod
    def non_empty_names(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values if value.strip()]
        if len(cleaned) != len(values):
            raise ValueError("keyword and field names must be non-empty")
        return cleaned


class MetricScore(BaseModel):
    name: str
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    passed: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class RetrievedContext(BaseModel):
    text: str
    source_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    similarity: float | None = None
    distance: float | None = None


class TokenUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ExecutionInfo(BaseModel):
    status: str = "executed"
    error: str | None = None
    failure_category: str | None = None
    latency_ms: float | None = None
    token_usage: TokenUsage | None = None


class JudgeResult(BaseModel):
    criterion: str
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    passed: bool | None = None
    explanation: str
    evidence: list[str] = Field(default_factory=list)
    evaluator: str = "gemini_llm_judge"
    model: str
    execution: ExecutionInfo = Field(default_factory=ExecutionInfo)


class EvaluationResult(BaseModel):
    case_id: str
    answer: Any
    retrieved_context: list[RetrievedContext] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    metric_scores: list[MetricScore]
    judge_scores: list[JudgeResult] = Field(default_factory=list)
    passed: bool
    failures: list[str] = Field(default_factory=list)
    execution: ExecutionInfo = Field(default_factory=ExecutionInfo)


class EvaluationRun(BaseModel):
    id: str
    experiment_name: str
    dataset_path: str
    status: str
    aggregate_metrics: dict[str, float]
    pass_rate: float = Field(ge=0.0, le=1.0)
    results: list[EvaluationResult]
    failure_case_ids: list[str]
    created_at: datetime


class ExecuteEvaluationRequest(BaseModel):
    dataset_path: str = Field(min_length=1)
    experiment_name: str = Field(default="baseline", min_length=1)
    predictions: dict[str, Any]


class RunSummary(BaseModel):
    id: str
    experiment_name: str
    dataset_path: str
    status: str
    pass_rate: float
    aggregate_metrics: dict[str, float]
    failure_case_ids: list[str]
    created_at: datetime


class RAGQuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class RAGQuestionResponse(BaseModel):
    answer: str
    retrieved_context: list[RetrievedContext]
    source_ids: list[str]
    execution: ExecutionInfo = Field(default_factory=ExecutionInfo)


class RAGIndexRequest(BaseModel):
    knowledge_base_path: str = Field(default="data/knowledge_base")
    chunk_size: int = Field(default=600, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)


class RAGEvaluationRequest(BaseModel):
    dataset_path: str = Field(min_length=1)
    experiment_name: str = Field(default="rag-baseline", min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    criteria: list[str] = Field(default_factory=lambda: ["answer_relevance", "faithfulness"])
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class RAGIndexResponse(BaseModel):
    indexed_documents: int
    indexed_chunks: int
    collection: str


class DatasetCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name must not be empty")
        return value


class Dataset(DatasetCreate):
    id: str
    case_count: int = 0
    created_at: datetime
    updated_at: datetime


class TestCaseCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, min_length=1, max_length=200)
    question: str = Field(min_length=1, max_length=10000)
    expected_answer: str | None = Field(default=None, max_length=10000)
    context: str | None = Field(default=None, max_length=50000)
    actual_answer: str | None = Field(default=None, max_length=10000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class TestCaseUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=10000)
    expected_answer: str | None = Field(default=None, max_length=10000)
    context: str | None = Field(default=None, max_length=50000)
    actual_answer: str | None = Field(default=None, max_length=10000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class TestCase(TestCaseCreate):
    id: str
    created_at: datetime
    updated_at: datetime


class ImportRowError(BaseModel):
    row: int
    errors: list[str]


class ImportPreview(BaseModel):
    filename: str
    format: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    rows: list[TestCaseCreate]
    errors: list[ImportRowError]


class ImportResult(BaseModel):
    imported: int
    skipped: int
    errors: list[ImportRowError]


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    dataset_id: str = Field(min_length=1)
    mode: str = Field(default="existing_answers")
    candidate_model: str = Field(default="gemini-3.5-flash", min_length=1, max_length=200)
    judge_model: str = Field(default="gemini-3.5-flash", min_length=1, max_length=200)
    candidate_prompt: str = Field(default="Answer the question directly and accurately. Use the supplied context only when relevant.\n\nQuestion: {question}\nContext: {context}", max_length=20000)
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    metrics: list[str] = Field(default_factory=lambda: ["answer_correctness", "answer_relevance", "faithfulness", "context_relevance"])

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, value: str) -> str:
        if value not in {"existing_answers", "generate_and_evaluate"}:
            raise ValueError("mode must be existing_answers or generate_and_evaluate")
        return value

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, values: list[str]) -> list[str]:
        allowed = {"answer_correctness", "answer_relevance", "faithfulness", "context_relevance"}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"Unsupported metrics: {', '.join(unknown)}")
        if not values:
            raise ValueError("At least one metric is required")
        return list(dict.fromkeys(values))


class ExperimentRun(BaseModel):
    id: str
    name: str
    dataset_id: str
    dataset_name: str
    mode: str
    status: str
    progress: int = Field(ge=0, le=100)
    total_cases: int = 0
    completed_cases: int = 0
    failed_cases: int = 0
    passed_cases: int = 0
    aggregate_metrics: dict[str, float] = Field(default_factory=dict)
    pass_rate: float | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class CaseResult(BaseModel):
    id: str
    run_id: str
    dataset_id: str
    case_id: str
    question: str
    reference_answer: str | None = None
    context: str | None = None
    actual_answer: str | None = None
    metric_scores: list[dict[str, Any]] = Field(default_factory=list)
    judge_summary: str | None = None
    status: str
    error: str | None = None
    failure_category: str | None = None
    latency_ms: float | None = None
    token_usage: dict[str, Any] = Field(default_factory=dict)
    model: str | None = None
    prompt: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    created_at: datetime


class SecretSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str = Field(min_length=8, max_length=4096)

    @field_validator("value")
    @classmethod
    def clean_secret(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value must not be empty")
        return value


class LangSmithSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    api_key: str | None = Field(default=None, max_length=4096)
    project: str = Field(default="evalforge", min_length=1, max_length=200)
    endpoint: str | None = Field(default=None, max_length=500)


class ProviderStatus(BaseModel):
    provider: str = "google_gemini"
    configured: bool = False
    source: str = "not_configured"
    masked: str | None = None
    connection_status: str = "not_tested"
    supported_models: list[str] = Field(default_factory=list)


class ObservabilityStatus(BaseModel):
    enabled: bool = False
    configured: bool = False
    masked: str | None = None
    project: str = "evalforge"
    endpoint: str | None = None
    connection_status: str = "not_tested"
    privacy_notice: str


class ExperimentComparison(BaseModel):
    dataset_id: str
    runs: list[dict[str, Any]]
    metric_deltas: dict[str, dict[str, float]]
    regressions: list[dict[str, Any]]
