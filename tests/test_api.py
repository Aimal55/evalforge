from fastapi.testclient import TestClient

from evalforge.api.app import app, store


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_runs_endpoint_returns_empty_or_saved_runs():
    with TestClient(app) as client:
        response = client.get("/runs")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_sqlite_store_round_trip(tmp_path):
    from evalforge.core.runner import EvaluationRunner
    from evalforge.core.schemas import EvaluationCase
    from evalforge.storage.sqlite import SQLiteStore

    database = tmp_path / "test.db"
    test_store = SQLiteStore(database)
    case = EvaluationCase(id="one", prompt="Question", reference_answer="Answer")
    run = EvaluationRunner().run(
        [case], {"one": "Answer"}, experiment_name="round-trip", dataset_path="test.jsonl"
    )

    test_store.save_run(run)
    loaded = test_store.get_run(run.id)

    assert loaded is not None
    assert loaded.id == run.id
    assert loaded.results[0].passed is True


def test_dataset_lab_crud_and_persistence(tmp_path):
    from fastapi.testclient import TestClient
    from evalforge.api.app import app, store

    with TestClient(app) as client:
        created = client.post("/api/v1/datasets", json={"name": "Support cases", "description": "Test"})
        assert created.status_code == 201
        dataset = created.json()

        listed = client.get("/api/v1/datasets")
        assert listed.status_code == 200
        assert any(item["id"] == dataset["id"] for item in listed.json())

        case = client.post(
            f"/api/v1/datasets/{dataset['id']}/cases",
            json={"id": "case-1", "question": "How do I reset my password?", "expected_answer": "Use Forgot password.", "metadata": {"category": "account"}},
        )
        assert case.status_code == 201

        cases = client.get(f"/api/v1/datasets/{dataset['id']}/cases")
        assert cases.status_code == 200
        assert cases.json()[0]["id"] == "case-1"

        updated = client.put(
            f"/api/v1/datasets/{dataset['id']}/cases/case-1",
            json={"question": "Reset password", "expected_answer": "Use the reset link.", "context": "Login help", "actual_answer": None, "metadata": {}},
        )
        assert updated.status_code == 200
        assert updated.json()["expected_answer"] == "Use the reset link."

        deleted = client.delete(f"/api/v1/datasets/{dataset['id']}/cases/case-1")
        assert deleted.status_code == 204


def test_dataset_import_preview_and_sample():
    from fastapi.testclient import TestClient
    from evalforge.api.app import app

    with TestClient(app) as client:
        preview = client.post(
            "/api/v1/datasets/import/preview",
            files={"file": ("cases.jsonl", '{"question":"Valid"}\n{"expected_answer":"Missing question"}\n', "application/json")},
        )
        assert preview.status_code == 200
        body = preview.json()
        assert body["valid_rows"] == 1
        assert body["invalid_rows"] == 1
        assert body["errors"][0]["row"] == 2

        sample = client.post("/api/v1/datasets/load-sample")
        assert sample.status_code == 201
        assert sample.json()["case_count"] == 3


def test_experiment_persistence_and_missing_credentials():
    from fastapi.testclient import TestClient
    from evalforge.api.app import app

    with TestClient(app) as client:
        dataset = client.post("/api/v1/datasets", json={"name": "Experiment test"}).json()
        client.post(
            f"/api/v1/datasets/{dataset['id']}/cases",
            json={"id": "exp-1", "question": "What is EvalForge?", "expected_answer": "A local evaluation platform", "actual_answer": "EvalForge evaluates LLM applications"},
        )
        started = client.post("/api/v1/experiments", json={
            "name": "Deterministic baseline",
            "dataset_id": dataset["id"],
            "mode": "existing_answers",
            "candidate_model": "gemini-2.0-flash",
            "judge_model": "gemini-2.0-flash",
            "candidate_prompt": "Answer {question}",
            "threshold": 0.7,
            "metrics": ["answer_correctness", "answer_relevance"],
        })
        assert started.status_code == 202
        run = started.json()

        status = client.get(f"/api/v1/experiments/{run['id']}")
        assert status.status_code == 200
        assert status.json()["total_cases"] == 1

        exported = client.get(f"/api/v1/experiments/{run['id']}/export?format=json")
        assert exported.status_code == 200
        assert "experiment" in exported.text


def test_experiment_validation_and_comparison_requirements():
    from fastapi.testclient import TestClient
    from evalforge.api.app import app

    with TestClient(app) as client:
        invalid = client.post("/api/v1/experiments", json={
            "name": "Invalid mode",
            "dataset_id": "missing",
            "mode": "unknown",
        })
        assert invalid.status_code == 422

        compare = client.post("/api/v1/experiments/compare", json=["one"])
        assert compare.status_code == 400


def test_encrypted_credential_store_round_trip(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet
    from evalforge.storage.credentials import CredentialStore

    key = Fernet.generate_key().decode("ascii")
    monkeypatch.setenv("EVALFORGE_CREDENTIALS_KEY", key)
    store = CredentialStore(tmp_path)
    store.update({"gemini_api_key": "fake-test-key", "langsmith_enabled": False})

    loaded = store.load()
    assert loaded["gemini_api_key"] == "fake-test-key"
    assert store.file.read_bytes() != b"fake-test-key"
    store.remove(["gemini_api_key"])
    assert "gemini_api_key" not in store.load()


def test_provider_status_never_returns_secret(monkeypatch, tmp_path):
    from cryptography.fernet import Fernet
    from fastapi.testclient import TestClient
    from evalforge.api.app import app, credential_store

    monkeypatch.setenv("EVALFORGE_CREDENTIALS_KEY", Fernet.generate_key().decode("ascii") )
    credential_store.directory = tmp_path / ".evalforge-secrets"
    credential_store.file = credential_store.directory / "credentials.json"

    with TestClient(app) as client:
        response = client.post("/api/v1/settings/provider/gemini", json={"value": "fake-gemini-secret-123"})
        assert response.status_code == 200
        body = response.json()
        assert body["configured"] is True
        assert body["masked"]
        assert "fake-gemini-secret-123" not in str(body)


def test_gemini_provider_missing_credentials_is_safe(monkeypatch):
    import evalforge.providers.gemini as gemini_module
    from evalforge.providers.gemini import GeminiProvider, GeminiProviderError

    monkeypatch.setattr(gemini_module, "GEMINI_API_KEY", None)
    monkeypatch.setattr(gemini_module, "GEMINI_MODEL", "gemini-3.5-flash")
    provider = GeminiProvider(api_key=None)
    try:
        provider.require_configured()
        assert False, "missing credentials should raise"
    except GeminiProviderError as exc:
        assert exc.category == "missing_credentials"
        assert "GOOGLE_API_KEY" in str(exc) or "GEMINI_API_KEY" in str(exc)


def test_langgraph_evaluation_only_saves_real_shaped_result(tmp_path):
    from evalforge.core.evaluation_graph import EvaluationGraph
    from evalforge.core.schemas import DatasetCreate, TestCaseCreate, ExecutionInfo, JudgeResult, ExperimentRequest
    from evalforge.storage.sqlite import SQLiteStore

    store = SQLiteStore(tmp_path / "graph.db")
    dataset = store.create_dataset(DatasetCreate(name="Graph test"))
    case = store.create_test_case(dataset.id, TestCaseCreate(
        id="graph-1", question="What is EvalForge?",
        expected_answer="A local evaluation platform",
        actual_answer="EvalForge is a local evaluation platform",
        context="EvalForge evaluates language model applications locally.",
    ))

    def mock_judge(**kwargs):
        return JudgeResult(
            criterion=kwargs["criterion"], score=0.9, passed=True,
            explanation="Mocked evidence-supported judgment", evidence=["mock evidence"],
            model="mock-model", execution=ExecutionInfo(status="executed"),
        )

    experiment = store.create_experiment(ExperimentRequest(
        name="Graph persistence test", dataset_id=dataset.id,
        mode="existing_answers", candidate_model="mock-model", judge_model="mock-model",
    ))
    graph = EvaluationGraph({"store": store, "candidate_generator": None, "judge": mock_judge})
    final = graph.invoke({
        "run_id": experiment.id, "dataset_id": dataset.id,
        "mode": "existing_answers", "candidate_model": "mock-model",
        "judge_model": "mock-model", "candidate_prompt": "{question} {context}",
        "threshold": 0.7,
        "metrics": ["answer_correctness", "faithfulness", "answer_relevance", "context_relevance"],
        "case": case, "total_cases": 1, "completed_cases": 0,
        "failed_cases": 0, "passed_cases": 0,
        "metric_totals": {}, "metric_counts": {},
    })

    assert final["status"] == "completed"
    assert final["completed_cases"] == 1


def test_langgraph_missing_actual_answer_is_failed_not_zero_score(tmp_path):
    from evalforge.core.evaluation_graph import EvaluationGraph
    from evalforge.core.schemas import DatasetCreate, TestCaseCreate, ExperimentRequest
    from evalforge.storage.sqlite import SQLiteStore

    store = SQLiteStore(tmp_path / "graph-missing.db")
    dataset = store.create_dataset(DatasetCreate(name="Missing answer test"))
    case = store.create_test_case(dataset.id, TestCaseCreate(id="missing-1", question="Question"))
    experiment = store.create_experiment(ExperimentRequest(
        name="Missing answer graph test", dataset_id=dataset.id,
        mode="existing_answers", candidate_model="mock-model", judge_model="mock-model",
    ))
    graph = EvaluationGraph({"store": store, "candidate_generator": None, "judge": None})
    final = graph.invoke({
        "run_id": experiment.id, "dataset_id": dataset.id,
        "mode": "existing_answers", "candidate_model": "mock-model",
        "judge_model": "mock-model", "candidate_prompt": "{question}",
        "threshold": 0.7, "metrics": ["answer_relevance"], "case": case,
        "total_cases": 1, "completed_cases": 0, "failed_cases": 0,
        "passed_cases": 0, "metric_totals": {}, "metric_counts": {},
    })

    assert final["status"] == "failed"
    assert final["failure_category"] == "missing_input"


def test_langgraph_answer_correctness_accepts_semantically_equivalent_fifa_answer(tmp_path):
    from evalforge.core.evaluation_graph import EvaluationGraph
    from evalforge.core.schemas import DatasetCreate, TestCaseCreate, ExperimentRequest, ExecutionInfo, JudgeResult
    from evalforge.storage.sqlite import SQLiteStore

    store = SQLiteStore(tmp_path / "graph-fifa.db")
    dataset = store.create_dataset(DatasetCreate(name="FIFA test"))
    reference = "A player is offside if they are nearer to the opponent's goal line than both the ball and the second-last opponent."
    candidate = "Offside occurs when an attacker is closer to the goal line than the ball and the second-to-last defender."
    case = store.create_test_case(dataset.id, TestCaseCreate(
        id="fifa-offside", question="When is a player in an offside position?",
        expected_answer=reference, actual_answer=candidate,
        context="The offside rule compares the player with the ball and defenders.",
    ))
    experiment = store.create_experiment(ExperimentRequest(
        name="FIFA semantic correctness", dataset_id=dataset.id,
        mode="existing_answers", candidate_model="mock-model", judge_model="mock-model",
    ))

    def semantic_judge(**kwargs):
        return JudgeResult(
            criterion="answer_correctness", score=1.0, passed=True,
            explanation="The answers are semantically equivalent and convey the same offside rule.",
            evidence=["goal line", "ball", "second-last defender"], model="mock-model",
            execution=ExecutionInfo(status="executed"),
        )

    graph = EvaluationGraph({"store": store, "candidate_generator": None, "judge": semantic_judge})
    final = graph.invoke({
        "run_id": experiment.id, "dataset_id": dataset.id,
        "mode": "existing_answers", "candidate_model": "mock-model", "judge_model": "mock-model",
        "candidate_prompt": "{question}", "threshold": 0.7,
        "metrics": ["answer_correctness"], "case": case, "total_cases": 1,
        "completed_cases": 0, "failed_cases": 0, "passed_cases": 0,
        "metric_totals": {}, "metric_counts": {},
    })

    assert final["status"] == "completed"
    result = store.get_case_result(experiment.id, case.id)
    correctness = next(score for score in result.metric_scores if score["name"] == "answer_correctness")
    assert correctness["score"] == 1.0
    assert correctness["passed"] is True
    assert correctness["details"]["method"] == "llm_judge"


def test_utf8_text_round_trips_through_dataset_json():
    from evalforge.core.schemas import TestCaseCreate
    payload = TestCaseCreate(question="Café — κόσμος — 日本語", expected_answer="Résumé and — punctuation", metadata={"label": "München"})
    encoded = payload.model_dump_json().encode("utf-8")
    decoded = TestCaseCreate.model_validate_json(encoded.decode("utf-8"))
    assert decoded.question == "Café — κόσμος — 日本語"
    assert decoded.expected_answer == "Résumé and — punctuation"
    assert decoded.metadata["label"] == "München"
