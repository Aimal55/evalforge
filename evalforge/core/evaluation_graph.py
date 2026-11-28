from typing import Annotated, Any, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from .langchain_services import GENERATION_PROMPT


class EvaluationGraphState(TypedDict, total=False):
    run_id: str
    dataset_id: str
    mode: Literal["existing_answers", "generate_and_evaluate"]
    candidate_model: str
    judge_model: str
    candidate_prompt: str
    threshold: float
    metrics: list[str]
    total_cases: int
    cases: list[Any]
    index: int
    case: Any
    actual_answer: str | None
    prompt_rendered: str
    scores: list[dict[str, Any]]
    explanations: list[str]
    latency_ms: float | None
    token_usage: dict[str, Any]
    status: Literal["completed", "failed"]
    error: str | None
    failure_category: str | None
    completed_cases: int
    failed_cases: int
    passed_cases: int
    progress: int
    metric_totals: dict[str, float]
    metric_counts: dict[str, int]


class EvaluationGraph:
    """Typed LangGraph workflow for one evaluation case."""

    def __init__(self, services: dict[str, Any] | None = None) -> None:
        self.services = services or {}
        workflow = StateGraph(EvaluationGraphState)
        workflow.add_node("load_dataset", self.load_dataset)
        workflow.add_node("generate_answers", self.generate_answers)
        workflow.add_node("evaluate_correctness", self.evaluate_correctness)
        workflow.add_node("evaluate_faithfulness", self.evaluate_faithfulness)
        workflow.add_node("evaluate_relevance", self.evaluate_relevance)
        workflow.add_node("aggregate_results", self.aggregate_results)
        workflow.add_node("persist_results", self.persist_results)

        workflow.add_edge(START, "load_dataset")
        workflow.add_conditional_edges("load_dataset", self.route_after_load, {
            "generate_answers": "generate_answers",
            "evaluate_correctness": "evaluate_correctness",
            "failed": "aggregate_results",
        })
        workflow.add_edge("generate_answers", "evaluate_correctness")
        workflow.add_edge("evaluate_correctness", "evaluate_faithfulness")
        workflow.add_edge("evaluate_faithfulness", "evaluate_relevance")
        workflow.add_edge("evaluate_relevance", "aggregate_results")
        workflow.add_edge("aggregate_results", "persist_results")
        workflow.add_edge("persist_results", END)
        self.graph = workflow.compile()

    def load_dataset(self, state: EvaluationGraphState) -> EvaluationGraphState:
        case = state["case"]
        state["actual_answer"] = case.actual_answer
        state["prompt_rendered"] = GENERATION_PROMPT.format_messages(
            question=case.question,
            context=case.context or "",
            instructions=state["candidate_prompt"],
        )
        state["scores"] = []
        state["explanations"] = []
        state["latency_ms"] = None
        state["token_usage"] = {}
        state["status"] = "completed"
        state["error"] = None
        state["failure_category"] = None

        if state["mode"] == "existing_answers" and not state["actual_answer"]:
            state["status"] = "failed"
            state["error"] = "Missing actual_answer"
            state["failure_category"] = "missing_input"
        return state

    def route_after_load(self, state: EvaluationGraphState) -> str:
        if state["status"] == "failed":
            return "failed"
        if state["mode"] == "generate_and_evaluate":
            return "generate_answers"
        return "evaluate_correctness"

    def generate_answers(self, state: EvaluationGraphState) -> EvaluationGraphState:
        generator = self.services.get("candidate_generator")
        if generator is None:
            state["status"] = "failed"
            state["error"] = "Candidate generator is not configured"
            state["failure_category"] = "missing_dependency"
            return state
        try:
            actual, metadata = generator(state["prompt_rendered"])
            state["actual_answer"] = actual
            state["latency_ms"] = metadata.get("latency_ms")
            state["token_usage"] = metadata.get("token_usage", {})
        except Exception as exc:
            state["status"] = "failed"
            state["error"] = str(exc)
            state["failure_category"] = getattr(exc, "category", "provider_error")
        return state

    def evaluate_correctness(self, state: EvaluationGraphState) -> EvaluationGraphState:
        if state["status"] == "failed":
            return state
        if "answer_correctness" not in state["metrics"]:
            return state
        actual = state["actual_answer"]
        expected = state["case"].expected_answer
        if not actual:
            state["status"] = "failed"
            state["error"] = "Missing generated or supplied answer"
            state["failure_category"] = "missing_input"
            return state
        if not expected:
            state["scores"].append({"name": "answer_correctness", "score": 0.0, "passed": False,
                                   "details": {"method": "deterministic", "reason": "missing_expected_answer"}})
            state["explanations"].append("Correctness was not scored because no reference answer was supplied.")
            return state

        judge = self.services.get("judge")
        if judge is None:
            state["status"] = "failed"
            state["error"] = "Correctness judge is not configured"
            state["failure_category"] = "missing_dependency"
            return state
        result = judge(question=state["case"].question, answer=actual, criterion="answer_correctness",
                       reference_answer=expected,
                       retrieved_context=[state["case"].context] if state["case"].context else None)
        if result.execution.status == "error":
            state["status"] = "failed"
            state["error"] = result.execution.error
            state["failure_category"] = result.execution.failure_category
            state["scores"].append({"name": "answer_correctness", "score": None, "passed": None,
                                   "details": {"status": "evaluation_error", "method": "llm_judge",
                                               "error": result.execution.error,
                                               "failure_category": result.execution.failure_category}})
            state["explanations"].append("Answer correctness could not be evaluated because the judge returned an error.")
            return state
        state["scores"].append({"name": "answer_correctness", "score": result.score,
                               "passed": result.passed,
                               "details": {"method": "llm_judge", "explanation": result.explanation,
                                           "evidence": result.evidence, "model": result.model}})
        state["explanations"].append(result.explanation)
        return state

    def evaluate_faithfulness(self, state: EvaluationGraphState) -> EvaluationGraphState:
        if state["status"] == "failed":
            return state
        if "faithfulness" not in state["metrics"]:
            return state
        case = state["case"]
        if not case.context:
            state["scores"].append({"name": "faithfulness", "score": 0.0, "passed": False,
                                   "details": {"method": "llm_judge", "reason": "missing_context"}})
            state["explanations"].append("Faithfulness was not scored because no context was supplied.")
            return state
        judge = self.services.get("judge")
        if judge is None:
            state["status"] = "failed"
            state["error"] = "Judge is not configured"
            state["failure_category"] = "missing_dependency"
            return state
        result = judge(question=case.question, answer=state["actual_answer"], criterion="faithfulness",
                       reference_answer=case.expected_answer, retrieved_context=[case.context])
        if result.execution.status == "error":
            state["status"] = "failed"
            state["error"] = result.execution.error
            state["failure_category"] = result.execution.failure_category
            state["scores"].append({"name": "faithfulness", "score": None, "passed": None,
                                   "details": {"status": "evaluation_error", "method": "llm_judge",
                                               "error": result.execution.error,
                                               "failure_category": result.execution.failure_category}})
            state["explanations"].append("Faithfulness could not be evaluated because the judge returned an error.")
            return state
        state["scores"].append({"name": "faithfulness", "score": result.score, "passed": result.passed,
                               "details": {"method": "llm_judge", "explanation": result.explanation,
                                           "evidence": result.evidence, "model": result.model}})
        state["explanations"].append(result.explanation)
        return state

    def evaluate_relevance(self, state: EvaluationGraphState) -> EvaluationGraphState:
        if state["status"] == "failed":
            return state
        judge = self.services.get("judge")
        case = state["case"]
        for metric in ("answer_relevance", "context_relevance"):
            if metric not in state["metrics"]:
                continue
            if metric == "context_relevance" and not case.context:
                state["scores"].append({"name": metric, "score": 0.0, "passed": False,
                                       "details": {"method": "llm_judge", "reason": "missing_context"}})
                state["explanations"].append("Context relevance was not scored because no context was supplied.")
                continue
            if judge is None:
                state["status"] = "failed"
                state["error"] = "Judge is not configured"
                state["failure_category"] = "missing_dependency"
                return state
            criterion = "context_relevance" if metric == "context_relevance" else "answer_relevance"
            result = judge(question=case.question, answer=state["actual_answer"], criterion=criterion,
                           reference_answer=case.expected_answer,
                           retrieved_context=[case.context] if case.context else None)
            if result.execution.status == "error":
                state["status"] = "failed"
                state["error"] = result.execution.error
                state["failure_category"] = result.execution.failure_category
                state["scores"].append({"name": metric, "score": None, "passed": None,
                                       "details": {"status": "evaluation_error", "method": "llm_judge",
                                                   "error": result.execution.error,
                                                   "failure_category": result.execution.failure_category}})
                state["explanations"].append(f"{metric} could not be evaluated because the judge returned an error.")
                return state
            state["scores"].append({"name": metric, "score": result.score, "passed": result.passed,
                                   "details": {"method": "llm_judge", "explanation": result.explanation,
                                               "evidence": result.evidence, "model": result.model}})
            state["explanations"].append(result.explanation)
        return state

    def aggregate_results(self, state: EvaluationGraphState) -> EvaluationGraphState:
        if state["status"] == "failed":
            state["passed_cases"] = state.get("passed_cases", 0)
        else:
            evaluable_scores = [score for score in state["scores"] if score.get("score") is not None]
            state["passed_cases"] = state.get("passed_cases", 0) + (1 if evaluable_scores and all(score.get("passed") is True for score in evaluable_scores) else 0)
        if state["status"] == "failed":
            state["failed_cases"] = state.get("failed_cases", 0) + 1
        else:
            state["failed_cases"] = state.get("failed_cases", 0)
        for score in state["scores"]:
            name = score["name"]
            score_value = score.get("score")
            if score_value is None:
                continue
            state["metric_totals"][name] = state["metric_totals"].get(name, 0.0) + float(score_value)
            state["metric_counts"][name] = state["metric_counts"].get(name, 0) + 1
        state["completed_cases"] = state.get("completed_cases", 0) + 1
        state["progress"] = round(state["completed_cases"] * 100 / max(state["total_cases"], 1))
        return state

    def persist_results(self, state: EvaluationGraphState) -> EvaluationGraphState:
        store = self.services["store"]
        case = state["case"]
        store.upsert_case_result({
            "run_id": state["run_id"], "dataset_id": state["dataset_id"], "case_id": case.id,
            "question": case.question, "reference_answer": case.expected_answer, "context": case.context,
            "actual_answer": state["actual_answer"], "metric_scores": state["scores"],
            "judge_summary": " ".join(state["explanations"]) if state["explanations"] else None,
            "status": state["status"], "error": state["error"], "failure_category": state["failure_category"],
            "latency_ms": state["latency_ms"], "token_usage": state["token_usage"],
            "model": state["judge_model"] if state["status"] == "completed" else state["candidate_model"],
            "prompt": ("\n".join(getattr(message, "content", str(message)) for message in state["prompt_rendered"])
                       if isinstance(state["prompt_rendered"], (list, tuple))
                       else str(state["prompt_rendered"])),
        })
        return state

    def invoke(self, state: EvaluationGraphState) -> EvaluationGraphState:
        return self.graph.invoke(state)
