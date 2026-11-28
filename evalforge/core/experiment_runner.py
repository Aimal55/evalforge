import threading

from .evaluation_graph import EvaluationGraph
from .langchain_services import create_gemini_chat, get_configured_gemini_key, GENERATION_PROMPT
from .schemas import ExperimentRequest
from ..storage.sqlite import SQLiteStore

_lock = threading.Lock()
_active: dict[str, threading.Thread] = {}


def execute_experiment_legacy(store, run_id: str) -> None:
    run = store.get_experiment(run_id)
    if run is None:
        return
    config = ExperimentRequest.model_validate(run.configuration)
    cases = store.list_test_cases(run.dataset_id)
    store.update_experiment_status(run_id, "running", started=True, progress=0)

    provider = GeminiProvider(model=config.candidate_model)
    judge = GeminiJudge(provider=GeminiProvider(model=config.judge_model), threshold=config.threshold)
    metric_totals = {metric: 0.0 for metric in config.metrics}
    metric_counts = {metric: 0 for metric in config.metrics}
    completed = 0
    failed = 0
    passed = 0

    existing_results = {result.case_id: result for result in store.list_case_results(run_id)}

    for index, case in enumerate(cases, start=1):
        existing = existing_results.get(case.id)
        if existing is not None and existing.status == "completed":
            completed += 1
            if existing.metric_scores:
                for score in existing.metric_scores:
                    name = score["name"]
                    if name in metric_totals:
                        metric_totals[name] += float(score["score"])
                        metric_counts[name] += 1
            passed += 1
            store.update_experiment_status(run_id, "running", progress=round(completed * 100 / max(len(cases), 1)),
                                          completed_cases=completed, failed_cases=failed,
                                          passed_cases=passed)
            continue

        try:
            actual = case.actual_answer
            candidate_prompt = config.candidate_prompt.replace("{question}", case.question).replace("{context}", case.context or "")
            if config.mode == "generate_and_evaluate":
                try:
                    rendered = GENERATION_PROMPT.format_messages(
                        question=case.question,
                        context="",
                        instructions=config.candidate_prompt,
                    )
                    actual, candidate_metadata = provider.generate_text_langchain(rendered)
                except GeminiProviderError as exc:
                    store.upsert_case_result({
                        "run_id": run_id, "dataset_id": run.dataset_id, "case_id": case.id,
                        "question": case.question, "reference_answer": case.expected_answer,
                        "context": case.context, "actual_answer": None, "metric_scores": [],
                        "judge_summary": None, "status": "failed", "error": str(exc),
                        "failure_category": exc.category, "latency_ms": None,
                        "token_usage": {}, "model": config.candidate_model, "prompt": candidate_prompt,
                    })
                    failed += 1
                    completed += 1
                    store.update_experiment_status(run_id, "running", progress=round(completed * 100 / max(len(cases), 1)),
                                                  completed_cases=completed, failed_cases=failed,
                                                  passed_cases=passed)
                    continue

            if config.mode == "existing_answers" and (actual is None or not actual.strip()):
                store.upsert_case_result({
                    "run_id": run_id, "dataset_id": run.dataset_id, "case_id": case.id,
                    "question": case.question, "reference_answer": case.expected_answer,
                    "context": case.context, "actual_answer": None, "metric_scores": [],
                    "judge_summary": None, "status": "failed", "error": "Missing actual_answer",
                    "failure_category": "missing_input", "latency_ms": None,
                    "token_usage": {}, "model": config.candidate_model, "prompt": candidate_prompt,
                })
                failed += 1
                completed += 1
                store.update_experiment_status(run_id, "running", progress=round(completed * 100 / max(len(cases), 1)),
                                              completed_cases=completed, failed_cases=failed, passed_cases=passed)
                continue

            scores = []
            explanations = []
            judge_failed = False
            latency = None
            usage = {}

            if "answer_correctness" in config.metrics:
                if not case.expected_answer:
                    scores.append({"name": "answer_correctness", "score": 0.0, "passed": False,
                                   "details": {"method": "llm_judge", "reason": "missing_expected_answer"}})
                    explanations.append("Correctness was not scored because no reference answer was supplied.")
                else:
                    correctness = judge.evaluate(
                        question=case.question, answer=actual, criterion="answer_correctness",
                        reference_answer=case.expected_answer,
                        retrieved_context=[case.context] if case.context else None,
                        instructions=candidate_prompt,
                    )
                    scores.append({"name": "answer_correctness", "score": correctness.score,
                                   "passed": correctness.passed,
                                   "details": {"method": "llm_judge", "explanation": correctness.explanation,
                                               "evidence": correctness.evidence, "model": correctness.model}})
                    explanations.append(correctness.explanation)
                    if correctness.execution.status == "error":
                        judge_failed = True

            semantic_metrics = {
                "answer_relevance": "answer_relevance",
                "faithfulness": "faithfulness",
                "context_relevance": "answer_relevance" if not case.context else "answer_relevance",
            }
            for metric in ("answer_relevance", "faithfulness", "context_relevance"):
                if metric not in config.metrics:
                    continue
                if metric == "faithfulness" and not case.context:
                    scores.append({"name": metric, "score": 0.0, "passed": False,
                                   "details": {"method": "llm_judge", "reason": "missing_context"}})
                    explanations.append("Faithfulness was not scored because no context was supplied.")
                    continue
                if metric == "context_relevance" and not case.context:
                    scores.append({"name": metric, "score": 0.0, "passed": False,
                                   "details": {"method": "llm_judge", "reason": "missing_context"}})
                    explanations.append("Context relevance was not scored because no context was supplied.")
                    continue

                criterion = "faithfulness" if metric == "faithfulness" else metric
                judge_result = judge.evaluate(
                    question=case.question,
                    answer=actual,
                    criterion=criterion,
                    reference_answer=case.expected_answer,
                    retrieved_context=[case.context] if case.context else None,
                    instructions=candidate_prompt,
                )
                score_payload = {
                    "name": metric,
                    "score": judge_result.score,
                    "passed": judge_result.passed,
                    "details": {
                        "method": "llm_judge",
                        "explanation": judge_result.explanation,
                        "evidence": judge_result.evidence,
                        "model": judge_result.model,
                    },
                }
                scores.append(score_payload)
                explanations.append(judge_result.explanation)
                latency = judge_result.execution.latency_ms
                usage = judge_result.execution.token_usage.model_dump(exclude_none=True)
                if judge_result.execution.status == "error":
                    judge_failed = True

            if judge_failed:
                failed += 1
                status = "failed"
                error = "One or more judge evaluations failed"
                case_passed = False
                failure_category = "judge_error"
            else:
                status = "completed"
                error = None
                failure_category = None
                case_passed = all(score["passed"] for score in scores)
                if case_passed:
                    passed += 1

            for score in scores:
                name = score["name"]
                if name in metric_totals:
                    metric_totals[name] += score["score"]
                    metric_counts[name] += 1

            store.upsert_case_result({
                "run_id": run_id, "dataset_id": run.dataset_id, "case_id": case.id,
                "question": case.question, "reference_answer": case.expected_answer,
                "context": case.context, "actual_answer": actual, "metric_scores": scores,
                "judge_summary": " ".join(explanations) if explanations else None,
                "status": status, "error": error, "failure_category": failure_category,
                "latency_ms": latency, "token_usage": usage,
                "model": config.judge_model, "prompt": candidate_prompt,
            })
        except Exception as exc:
            failed += 1
            store.upsert_case_result({
                "run_id": run_id, "dataset_id": run.dataset_id, "case_id": case.id,
                "question": case.question, "reference_answer": case.expected_answer,
                "context": case.context, "actual_answer": None, "metric_scores": [],
                "judge_summary": None, "status": "failed", "error": str(exc),
                "failure_category": "unexpected_error", "latency_ms": None,
                "token_usage": {}, "model": config.candidate_model, "prompt": candidate_prompt,
            })

        completed += 1
        progress = round(completed * 100 / max(len(cases), 1))
        store.update_experiment_status(run_id, "running", progress=progress,
                                      completed_cases=completed, failed_cases=failed,
                                      passed_cases=passed)

    aggregate = {
        metric: round(total / metric_counts[metric], 6)
        for metric, total in metric_totals.items() if metric_counts[metric]
    }
    evaluated_cases = max(completed - failed, 0)
    pass_rate = round(passed / evaluated_cases, 6) if evaluated_cases else None
    store.update_experiment_status(run_id, "completed", progress=100,
                                   completed_cases=completed, failed_cases=failed,
                                   passed_cases=passed, aggregate_metrics=aggregate,
                                   pass_rate=pass_rate, completed=True)


def execute_experiment(store, run_id: str) -> None:
    run = store.get_experiment(run_id)
    if run is None:
        return
    config = ExperimentRequest.model_validate(run.configuration)
    cases = store.list_test_cases(run.dataset_id)
    existing_results = {result.case_id: result for result in store.list_case_results(run_id)}
    store.update_experiment_status(run_id, "running", started=True, progress=0)

    provider_key = get_configured_gemini_key()
    if config.mode == "generate_and_evaluate" and not provider_key:
        for case in cases:
            store.upsert_case_result({
                "run_id": run_id, "dataset_id": run.dataset_id, "case_id": case.id,
                "question": case.question, "reference_answer": case.expected_answer,
                "context": case.context, "actual_answer": None, "metric_scores": [],
                "judge_summary": None, "status": "failed",
                "error": "GOOGLE_API_KEY or a saved Gemini key is required for answer generation",
                "failure_category": "missing_credentials", "latency_ms": None,
                "token_usage": {}, "model": config.candidate_model,
                "prompt": config.candidate_prompt,
            })
        store.update_experiment_status(run_id, "completed", progress=100,
                                      completed_cases=len(cases), failed_cases=len(cases),
                                      passed_cases=0, aggregate_metrics={}, pass_rate=0.0,
                                      completed=True, error="Missing Gemini credentials")
        return

    candidate_generator = None
    if config.mode == "generate_and_evaluate" and provider_key:
        candidate_chat = create_gemini_chat(config.candidate_model, provider_key)

        def candidate_generator(prompt):
            import time
            started = time.perf_counter()
            rendered = GENERATION_PROMPT.format_messages(
                question=prompt,
                context="",
                instructions=config.candidate_prompt,
            )
            response = candidate_chat.invoke(prompt)
            text = str(response.content).strip()
            usage = getattr(response, "usage_metadata", None) or {}
            return text, {
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "token_usage": {
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                },
            }

    judge = None
    if provider_key:
        from ..providers.gemini import GeminiProvider
        from ..providers.judge import GeminiJudge

        def judge(question: str, answer: str, criterion: str, reference_answer: str | None = None,
                  retrieved_context: list[str] | None = None):
            judge_service = GeminiJudge(
                provider=GeminiProvider(api_key=provider_key, model=config.judge_model),
                threshold=config.threshold,
            )
            return judge_service.evaluate(
                question=question,
                answer=answer,
                criterion=criterion,
                reference_answer=reference_answer,
                retrieved_context=retrieved_context,
            )

    metric_totals = {metric: 0.0 for metric in config.metrics}
    metric_counts = {metric: 0 for metric in config.metrics}
    completed = failed = passed = 0
    graph = EvaluationGraph({"store": store, "candidate_generator": candidate_generator, "judge": judge})

    for case in cases:
        existing = existing_results.get(case.id)
        if existing is not None and existing.status == "completed":
            completed += 1
            passed += 1
            for score in existing.metric_scores:
                name = score["name"]
                if name in metric_totals:
                    metric_totals[name] += float(score["score"])
                    metric_counts[name] += 1
            store.update_experiment_status(run_id, "running", progress=round(completed * 100 / max(len(cases), 1)),
                                          completed_cases=completed, failed_cases=failed,
                                          passed_cases=passed)
            continue

        state = {
            "run_id": run_id, "dataset_id": run.dataset_id, "mode": config.mode,
            "candidate_model": config.candidate_model, "judge_model": config.judge_model,
            "candidate_prompt": config.candidate_prompt, "threshold": config.threshold,
            "metrics": config.metrics, "case": case, "total_cases": len(cases),
            "completed_cases": completed, "failed_cases": failed, "passed_cases": passed,
            "metric_totals": metric_totals, "metric_counts": metric_counts,
        }
        final_state = graph.invoke(state)
        completed = final_state["completed_cases"]
        failed = final_state["failed_cases"]
        passed = final_state["passed_cases"]
        store.update_experiment_status(run_id, "running", progress=final_state["progress"],
                                      completed_cases=completed, failed_cases=failed,
                                      passed_cases=passed)

    aggregate = {
        metric: round(total / metric_counts[metric], 6)
        for metric, total in metric_totals.items() if metric_counts[metric]
    }
    evaluated_cases = max(completed - failed, 0)
    pass_rate = round(passed / evaluated_cases, 6) if evaluated_cases else None
    store.update_experiment_status(run_id, "completed", progress=100,
                                   completed_cases=completed, failed_cases=failed,
                                   passed_cases=passed, aggregate_metrics=aggregate,
                                   pass_rate=pass_rate, completed=True)


def start_experiment(store, run_id: str) -> None:
    with _lock:
        existing = _active.get(run_id)
        if existing and existing.is_alive():
            return
        thread = threading.Thread(target=execute_experiment, args=(store, run_id), daemon=True)
        _active[run_id] = thread
        thread.start()
