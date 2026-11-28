# EvalForge

EvalForge is an integrated local LLM evaluation and experimentation platform for testing supplied answers or generating answers with Google Gemini, scoring them deterministically and semantically, storing runs in SQLite, and reviewing or exporting results.

## Architecture

```mermaid
flowchart LR
    UI[React + TypeScript + Vite] --> API[FastAPI]
    API --> DB[(SQLite)]
    API --> GEM[Google Gemini through LangChain]
    API --> JUDGE[LLM judge]
    API -. optional .-> LS[LangSmith]
```

The backend owns provider credentials, experiments, incremental results, exports, and persistence. The frontend never receives API keys.

## Windows quick start

```powershell
cd d:\work\EvalForge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env

uvicorn evalforge.api.app:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd d:\work\EvalForge\frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173`. API documentation is at `http://127.0.0.1:8000/docs`.

## Gemini configuration

Set the key only in your server environment or local `.env`:

```dotenv
GOOGLE_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash
GEMINI_JUDGE_MODEL=gemini-3.5-flash
```

The app remains usable without a key for Dataset Lab and deterministic workflows. Live runs report missing credentials or provider errors instead of fabricated scores.

## Evaluation workflow

1. Import or create a dataset.
2. Select existing-answer or generate-and-evaluate mode.
3. Configure candidate and judge models, prompt, metrics, and threshold.
4. Start the run asynchronously.
5. Inspect incrementally persisted progress and per-case results.
6. Retry failed cases while successful results remain intact.
7. Compare experiments and export JSON or CSV reports.

## Metrics

- `answer_correctness`: deterministic normalized exact match; not semantic ground truth.
- `answer_relevance`: Gemini LLM judge evaluates relevance to the question.
- `faithfulness`: Gemini LLM judge checks claims against supplied context and identifies unsupported claims.
- `context_relevance`: Gemini LLM judge evaluates supplied context relevance. Missing context is reported, not silently scored.

Judge outputs are validated and constrained from 0 to 1. Provider failures, malformed responses, missing credentials, missing answers, and missing evidence are failed evaluations, not zero scores.

## LangSmith (optional)

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=evalforge
```

EvalForge works without LangSmith. No LangSmith connection is claimed unless tracing and a key are configured. The Settings page reports status only; keys are never exposed to the frontend.

## Secure provider Settings

Generate a separate credentials encryption key:

```powershell
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Add the generated value to `.env`:

```dotenv
EVALFORGE_CREDENTIALS_KEY=your-generated-fernet-key
```

Do not commit `.env` or `.evalforge-secrets/`. Gemini and LangSmith keys saved in Settings are encrypted locally with Fernet. They are never stored plaintext in SQLite or returned by API status responses.

### Gemini

1. Visit https://aistudio.google.com/app/apikey.
2. Open Settings → AI Provider.
3. Enter the key and choose Save Key.
4. Choose Test Connection.
5. Success is shown only after a real Gemini response.

The UI displays only a masked key. Removing the key changes subsequent Gemini client initialization immediately. `GOOGLE_API_KEY` or `GEMINI_API_KEY` remains a server-environment alternative.

### LangSmith

Tracing is off by default. In Settings → Observability, enable tracing, enter the key and project, optionally enter an endpoint, save, and test the connection.

When enabled, LangChain may transmit prompts, answers, supplied context, metadata, timing, token usage, and evaluation results to the configured LangSmith service. Remove Key disables tracing and removes the stored key.

### Security limitation

EvalForge currently has no authentication. Run it only on a trusted local network or loopback. A public deployment requires authentication, authorization, HTTPS, and CSRF protection before exposing credential configuration.

## API endpoints

### Datasets

- `GET /api/v1/datasets`
- `POST /api/v1/datasets`
- `GET /api/v1/datasets/{dataset_id}`
- `DELETE /api/v1/datasets/{dataset_id}`
- `GET /api/v1/datasets/{dataset_id}/cases`
- `POST /api/v1/datasets/{dataset_id}/cases`
- `PUT /api/v1/datasets/{dataset_id}/cases/{case_id}`
- `DELETE /api/v1/datasets/{dataset_id}/cases/{case_id}`
- `POST /api/v1/datasets/import/preview`
- `POST /api/v1/datasets/{dataset_id}/import`
- `POST /api/v1/datasets/load-sample`

### Experiments

- `POST /api/v1/experiments`
- `GET /api/v1/experiments`
- `GET /api/v1/experiments/{run_id}`
- `GET /api/v1/experiments/{run_id}/results?status=completed|failed&search=...`
- `GET /api/v1/experiments/{run_id}/results/{case_id}`
- `POST /api/v1/experiments/{run_id}/retry`
- `POST /api/v1/experiments/compare`
- `GET /api/v1/experiments/{run_id}/export?format=json|csv`
- `GET /api/v1/settings/provider`

Existing `/evaluations/run`, `/runs`, and `/runs/{run_id}` Phase 1 endpoints remain available.

## Storage

Existing SQLite tables are preserved. Experiment runs and incremental case results are stored in `experiment_runs` and `evaluation_case_results`, with foreign keys, indexes, configuration snapshots, progress, status, errors, latency, token usage, and optional trace fields.

## Testing

```powershell
pytest
```

Optional real Gemini smoke test:

```powershell
python -c "from evalforge.providers.gemini import GeminiProvider; print(GeminiProvider().generate_text_langchain('Reply with exactly: EvalForge ready'))"
```

## Remaining limitations

- LangSmith tracing is optional and no trace link is invented when unavailable.
- Local daemon threads provide lightweight background execution but do not survive process restarts.
- Live Gemini operations require network access and can encounter quota, timeout, or provider errors.
- LLM judge metrics are semantic judgments, not ground truth.

## LangChain and LangGraph evaluation execution

LangChain and LangGraph are part of the actual experiment execution path.

- `evalforge/core/langchain_services.py` creates LangChain `ChatGoogleGenerativeAI` models and prompt templates. It resolves Gemini credentials from secure server storage or environment configuration.
- `evalforge/providers/judge.py` uses LangChain prompt templates and Pydantic structured outputs for validated judge responses.
- `evalforge/core/evaluation_graph.py` defines typed `EvaluationGraph` state and graph nodes: `load_dataset`, `generate_answers`, `evaluate_correctness`, `evaluate_faithfulness`, `evaluate_relevance`, `aggregate_results`, and `persist_results`.
- `evalforge/core/experiment_runner.py` invokes the graph for each experiment case, preserves successful retry results, updates progress, and persists aggregate metrics.

Evaluation-only runs skip `generate_answers` and use existing `actual_answer` values. Generation runs invoke the LangChain Gemini chat model. Missing credentials, missing answers, missing context, provider failures, and malformed judge outputs remain persisted failures rather than fabricated scores.

Run a real evaluation from the UI:

1. Configure Gemini in Settings → AI Provider.
2. Create or import a dataset in Datasets.
3. Open Evaluations and select the dataset.
4. Choose existing-answer or generate-and-evaluate mode.
5. Start the run and inspect progress/results under Experiments.
