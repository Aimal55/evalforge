import { FormEvent, useEffect, useMemo, useState } from 'react'
import { api, CaseResult, Dataset, ExperimentRun } from './api'
import DatasetLab from './App'

type Page = 'overview' | 'datasets' | 'evaluations' | 'experiments' | 'settings'

const metricInfo: Record<string, { label: string; description: string }> = {
  answer_correctness: { label: 'Answer correctness', description: 'Semantic correctness and factual accuracy versus the reference.' },
  faithfulness: { label: 'Faithfulness', description: 'Whether claims are supported by supplied context.' },
  answer_relevance: { label: 'Answer relevance', description: 'Whether the answer directly addresses the question.' },
  context_relevance: { label: 'Context relevance', description: 'Whether retrieved context helps answer the question.' },
}

export default function RedesignedApp() {
  const [page, setPage] = useState<Page>('overview')
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [runs, setRuns] = useState<ExperimentRun[]>([])
  const [provider, setProvider] = useState<any>(null)
  const [observability, setObservability] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [selectedRun, setSelectedRun] = useState<ExperimentRun | null>(null)
  const [results, setResults] = useState<CaseResult[]>([])
  const [comparison, setComparison] = useState<any>(null)
  const [statusFilter, setStatusFilter] = useState('')
  const [search, setSearch] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [onboardingVisible, setOnboardingVisible] = useState(() => localStorage.getItem('evalforge:onboarding') !== 'dismissed')
  const [geminiKey, setGeminiKey] = useState('')
  const [showGeminiKey, setShowGeminiKey] = useState(false)
  const [langsmithKey, setLangsmithKey] = useState('')
  const [showLangsmithKey, setShowLangsmithKey] = useState(false)
  const [langsmithEnabled, setLangsmithEnabled] = useState(false)
  const [langsmithProject, setLangsmithProject] = useState('evalforge')
  const [langsmithEndpoint, setLangsmithEndpoint] = useState('')
  const [form, setForm] = useState({
    name: 'Gemini baseline', dataset_id: '', mode: 'existing_answers' as 'existing_answers' | 'generate_and_evaluate',
    candidate_model: 'gemini-3.5-flash', judge_model: 'gemini-3.5-flash', threshold: 0.7,
    candidate_prompt: 'Answer the question directly and accurately. Use the supplied context only when relevant.\n\nQuestion: {question}\nContext: {context}',
  })

  async function refresh() {
    setLoading(true)
    try {
      const [datasetItems, runItems, providerInfo, observabilityInfo] = await Promise.all([api.datasets(), api.experiments(), api.provider(), api.observability()])
      setDatasets(datasetItems); setRuns(runItems); setProvider(providerInfo); setObservability(observabilityInfo)
      setLangsmithEnabled(observabilityInfo.enabled); setLangsmithProject(observabilityInfo.project); setLangsmithEndpoint(observabilityInfo.endpoint || '')
      setForm(value => (!value.dataset_id && datasetItems[0] ? { ...value, dataset_id: datasetItems[0].id, candidate_model: providerInfo.supported_models.includes(value.candidate_model) ? value.candidate_model : providerInfo.supported_models[0] || value.candidate_model, judge_model: providerInfo.supported_models.includes(value.judge_model) ? value.judge_model : providerInfo.supported_models[0] || value.judge_model } : value))
    } catch (err) { setError((err as Error).message) }
    finally { setLoading(false) }
  }

  useEffect(() => { refresh(); const timer = window.setInterval(refresh, 3000); return () => window.clearInterval(timer) }, [])

  useEffect(() => {
    if (!selectedRun) return
    api.results(selectedRun.id, statusFilter || undefined, search || undefined).then(setResults).catch(err => setError(err.message))
  }, [selectedRun, statusFilter, search])

  useEffect(() => {
    if (!selectedRun) return
    const timer = window.setInterval(async () => {
      try {
        const [run, resultItems] = await Promise.all([api.experiment(selectedRun.id), api.results(selectedRun.id, statusFilter || undefined, search || undefined)])
        setSelectedRun(run); setResults(resultItems)
        setRuns(items => items.map(item => item.id === run.id ? run : item))
      } catch (err) { setError((err as Error).message) }
    }, 3000)
    return () => window.clearInterval(timer)
  }, [selectedRun?.id, statusFilter, search])

  function dismissOnboarding() { setOnboardingVisible(false); localStorage.setItem('evalforge:onboarding', 'dismissed') }

  async function openRun(run: ExperimentRun) {
    setError(''); setSelectedRun(run); setPage('experiments')
    try { setResults(await api.results(run.id)) } catch (err) { setError((err as Error).message) }
  }

  async function startRun(event: FormEvent) {
    event.preventDefault(); setError(''); setSubmitting(true)
    try {
      if (form.mode === 'generate_and_evaluate' && !provider?.configured) throw new Error('Configure a Gemini API key before generating answers.')
      if (form.mode === 'existing_answers') {
        const cases = await api.cases(form.dataset_id)
        const missing = cases.filter(item => !item.actual_answer?.trim())
        if (missing.length) throw new Error(`${missing.length} test case${missing.length === 1 ? ' is' : 's are'} missing actual_answer. Add answers or choose Generate answers + evaluate.`)
      }
      const run = await api.startExperiment({ ...form, metrics: ['answer_correctness', 'answer_relevance', 'faithfulness', 'context_relevance'] })
      setNotice(`Started “${run.name}”`); setSelectedRun(run); setPage('experiments'); await refresh()
    } catch (err) { setError((err as Error).message) }
    finally { setSubmitting(false) }
  }

  async function saveGemini() {
    setSubmitting(true); setError('')
    try { setProvider(await api.saveGeminiKey(geminiKey)); setGeminiKey(''); setNotice('Gemini key saved securely on the server') }
    catch (err) { setError((err as Error).message) } finally { setSubmitting(false) }
  }

  async function testGemini() {
    try { const result = await api.testGemini(); await refresh(); result.status === 'connection_successful' ? setNotice(`Gemini connection verified with ${result.model}`) : setError(`Gemini test failed: ${result.message}`) } catch (err) { setError((err as Error).message) }
  }

  async function removeGemini() { if (!confirm('Remove the saved Gemini API key?')) return; try { setProvider(await api.removeGemini()); setNotice('Gemini key removed') } catch (err) { setError((err as Error).message) } }

  async function saveLangSmith() {
    setSubmitting(true)
    try { await api.saveLangSmith({ enabled: langsmithEnabled, project: langsmithProject, endpoint: langsmithEndpoint || undefined, ...(langsmithKey.trim() ? { api_key: langsmithKey.trim() } : {}) }); setLangsmithKey(''); setNotice(langsmithEnabled ? 'LangSmith tracing settings saved' : 'LangSmith tracing disabled'); await refresh() }
    catch (err) { setError((err as Error).message) } finally { setSubmitting(false) }
  }

  async function testLangSmith() { try { const result = await api.testLangSmith(); await refresh(); result.status === 'connection_successful' ? setNotice('LangSmith connection verified') : setError(`LangSmith test failed: ${result.message}`) } catch (err) { setError((err as Error).message) } }

  async function removeLangSmith() { if (!confirm('Remove the LangSmith key and disable tracing?')) return; try { await api.removeLangSmith(); setLangsmithKey(''); setLangsmithEnabled(false); setNotice('LangSmith key removed and tracing disabled'); await refresh() } catch (err) { setError((err as Error).message) } }

  async function retryRun(run: ExperimentRun) { try { await api.retry(run.id); setNotice('Retry started for failed cases'); await refresh(); setSelectedRun(await api.experiment(run.id)) } catch (err) { setError((err as Error).message) } }

  async function compareRuns() { if (runs.length < 2) { setError('Start at least two experiments to compare them'); return }; try { setComparison(await api.compare(runs.slice(0, 2).map(run => run.id))) } catch (err) { setError((err as Error).message) } }

  const recentFailed = useMemo(() => runs.filter(run => run.failed_cases > 0).length, [runs])
  const latest = runs[0]
  const selectedDataset = datasets.find(dataset => dataset.id === form.dataset_id)

  return <div className="ef-shell">
    <aside className="ef-sidebar">
      <button className="ef-brand" onClick={() => setPage('overview')} aria-label="EvalForge overview"><span className="ef-brandmark">EF</span><span><strong>EvalForge</strong><small>Evaluation workspace</small></span></button>
      <nav className="ef-nav" aria-label="Primary navigation">
        {(['overview', 'datasets', 'evaluations', 'experiments', 'settings'] as Page[]).map(item => <button key={item} className={page === item ? 'active' : ''} onClick={() => setPage(item)}><span className="nav-index">{item === 'overview' ? '01' : item === 'datasets' ? '02' : item === 'evaluations' ? '03' : item === 'experiments' ? '04' : '05'}</span>{item[0].toUpperCase() + item.slice(1)}</button>)}
      </nav>
      <button className="ef-help" onClick={() => { setPage('overview'); setOnboardingVisible(true) }}><span>About</span><small>How EvalForge works</small></button>
    </aside>

    <div className="ef-main">
      <header className="ef-topbar"><div><p>EvalForge / {page}</p><h1>{page === 'overview' ? 'Overview' : page === 'datasets' ? 'Datasets' : page === 'evaluations' ? 'New evaluation' : page === 'experiments' ? 'Experiments' : 'Settings'}</h1></div><div className="ef-top-actions"><span className={`ef-provider-status ${provider?.configured ? 'ready' : ''}`}><i />{provider?.configured ? 'Gemini configured' : 'Gemini not configured'}</span>{page !== 'evaluations' && <button className="ef-button primary" onClick={() => setPage('evaluations')}>New evaluation</button>}</div></header>
      <main className="ef-content">
        {error && <div className="ef-alert error" role="alert"><span>{error}</span><button aria-label="Dismiss error" onClick={() => setError('')}>×</button></div>}
        {notice && <div className="ef-alert success" role="status"><span>{notice}</span><button aria-label="Dismiss notice" onClick={() => setNotice('')}>×</button></div>}

        {page === 'datasets' && <div className="ef-dataset-shell"><DatasetLab /></div>}

        {page === 'overview' && <>
          {onboardingVisible && <section className="ef-onboarding"><div className="ef-onboarding-head"><div><p className="ef-eyebrow">Getting started</p><h2>Know when your AI is actually working.</h2><p>Evaluate LLM outputs against reference answers and context. Track quality, find failure patterns, and compare prompts and models with repeatable experiments.</p></div><button className="ef-icon-button" aria-label="Dismiss getting started" onClick={dismissOnboarding}>×</button></div><div className="ef-steps"><article><span>01</span><div><strong>Prepare a dataset</strong><p>Add questions, expected answers, and supporting context.</p><button onClick={() => setPage('datasets')}>Create dataset</button></div></article><article><span>02</span><div><strong>Run an evaluation</strong><p>Evaluate supplied answers or generate and judge candidate answers.</p><button onClick={() => setPage('evaluations')}>Run an evaluation</button></div></article><article><span>03</span><div><strong>Analyze and improve</strong><p>Review correctness, faithfulness, relevance, and failures.</p><button onClick={() => setPage('experiments')}>Explore experiments</button></div></article></div><div className="ef-how"><strong>How EvalForge works</strong><div><span><b>Dataset</b> repeatable test cases</span><span><b>Candidate</b> generates an answer only when enabled</span><span><b>Judge</b> an LLM evaluator that can make mistakes</span><span><b>Experiment</b> persists and compares real results</span></div></div></section>}
          <section className="ef-metric-grid" aria-label="Workspace metrics"><article><small>Datasets</small><strong>{loading ? '—' : datasets.length}</strong><p>{datasets.length === 1 ? '1 reusable collection' : 'Reusable collections'}</p></article><article><small>Experiments</small><strong>{loading ? '—' : runs.length}</strong><p>{runs.filter(run => run.status === 'running' || run.status === 'queued').length} currently active</p></article><article><small>Latest pass rate</small><strong>{latest?.pass_rate == null ? '—' : `${Math.round(latest.pass_rate * 100)}%`}</strong><p>{latest ? latest.name : 'No completed runs yet'}</p></article><article><small>Recent failures</small><strong>{loading ? '—' : recentFailed}</strong><p>{recentFailed === 1 ? 'run with failed cases' : 'runs with failed cases'}</p></article></section>
          <section className="ef-panel"><div className="ef-panel-head"><div><p className="ef-eyebrow">Recent activity</p><h2>Experiment history</h2></div>{runs.length > 0 && <button className="ef-button secondary" onClick={compareRuns}>Compare latest two</button>}</div>{runs.length === 0 ? <div className="ef-empty"><span className="ef-empty-mark">EF</span><h3>No experiments yet</h3><p>Create a dataset and run its first evaluation to see real results here.</p><button className="ef-button primary" onClick={() => setPage('datasets')}>Prepare a dataset</button></div> : <div className="ef-table" role="table"><div className="ef-table-head" role="row"><span>Experiment</span><span>Dataset</span><span>Status</span><span>Cases</span><span>Pass rate</span><span>Started</span><span /></div>{runs.map(run => <div className="ef-table-row" role="row" key={run.id}><strong>{run.name}</strong><span>{run.dataset_name}</span><span><b className={`ef-status ${run.status}`}>{run.status}</b></span><span>{run.completed_cases}/{run.total_cases}</span><span>{run.pass_rate == null ? '—' : `${Math.round(run.pass_rate * 100)}%`}</span><time>{new Date(run.created_at).toLocaleString()}</time><button onClick={() => openRun(run)}>Open</button></div>)}</div>}</section>
        </>}

        {page === 'evaluations' && <section className="ef-workflow"><div className="ef-panel-head"><div><p className="ef-eyebrow">Run configuration</p><h2>Configure evaluation</h2></div></div><form onSubmit={startRun}><div className="ef-form-grid"><label>Experiment name<input required value={form.name} onChange={event => setForm({ ...form, name: event.target.value })} /></label><label>Dataset<select required value={form.dataset_id} onChange={event => setForm({ ...form, dataset_id: event.target.value })}><option value="" disabled>Select a dataset</option>{datasets.map(dataset => <option value={dataset.id} key={dataset.id}>{dataset.name} · {dataset.case_count} cases</option>)}</select></label></div><fieldset className="ef-modes"><legend>Evaluation mode</legend><label className={form.mode === 'existing_answers' ? 'selected' : ''}><input type="radio" name="mode" checked={form.mode === 'existing_answers'} onChange={() => setForm({ ...form, mode: 'existing_answers' })} /><span><strong>Evaluate existing answers</strong><small>Use actual_answer values already stored in the dataset.</small></span></label><label className={form.mode === 'generate_and_evaluate' ? 'selected' : ''}><input type="radio" name="mode" checked={form.mode === 'generate_and_evaluate'} onChange={() => setForm({ ...form, mode: 'generate_and_evaluate' })} /><span><strong>Generate answers + evaluate</strong><small>Generate a candidate answer, save it, then pass it to the judge.</small></span></label></fieldset>{form.mode === 'generate_and_evaluate' && !provider?.configured && <div className="ef-inline-warning">Gemini is not configured. <button type="button" onClick={() => setPage('settings')}>Open provider settings</button></div>}<div className="ef-form-grid"><label>Candidate model<select value={form.candidate_model} onChange={event => setForm({ ...form, candidate_model: event.target.value })}>{provider?.supported_models?.map((model: string) => <option key={model}>{model}</option>)}</select></label><label>Judge model<select value={form.judge_model} onChange={event => setForm({ ...form, judge_model: event.target.value })}>{provider?.supported_models?.map((model: string) => <option key={model}>{model}</option>)}</select></label><label>Pass threshold<input type="number" min="0" max="1" step="0.05" value={form.threshold} onChange={event => setForm({ ...form, threshold: Number(event.target.value) })} /><small>Each score ranges from 0 to 1.</small></label></div>{form.mode === 'generate_and_evaluate' && <label>Candidate prompt<textarea rows={7} value={form.candidate_prompt} onChange={event => setForm({ ...form, candidate_prompt: event.target.value })} /></label>}<aside className="ef-run-summary"><p className="ef-eyebrow">Run summary</p><div><span>Dataset<strong>{selectedDataset?.name || 'Not selected'}</strong></span><span>Mode<strong>{form.mode === 'existing_answers' ? 'Existing answers' : 'Generate + evaluate'}</strong></span><span>Judge<strong>{form.judge_model}</strong></span><span>Threshold<strong>{Math.round(form.threshold * 100)}%</strong></span></div></aside><div className="ef-form-actions"><button type="button" className="ef-button secondary" onClick={() => setPage('overview')}>Cancel</button><button className="ef-button primary" disabled={submitting || !form.dataset_id || (form.mode === 'generate_and_evaluate' && !provider?.configured)}>{submitting ? 'Starting…' : 'Start evaluation'}</button></div></form></section>}

        {page === 'experiments' && <>
          {selectedRun ? <><div className="ef-run-heading"><div><p className="ef-eyebrow">{selectedRun.dataset_name}</p><h2>{selectedRun.name}</h2></div><div className="ef-run-actions"><a className="ef-button secondary" href={`http://127.0.0.1:8000/api/v1/experiments/${selectedRun.id}/export?format=json`}>Export JSON</a><a className="ef-button secondary" href={`http://127.0.0.1:8000/api/v1/experiments/${selectedRun.id}/export?format=csv`}>Export CSV</a>{selectedRun.failed_cases > 0 && <button className="ef-button primary" onClick={() => retryRun(selectedRun)}>Retry failed cases</button>}</div></div><section className="ef-metric-grid run"><article><small>Status</small><strong><b className={`ef-status ${selectedRun.status}`}>{selectedRun.status}</b></strong><p>{selectedRun.progress}% reported complete</p></article><article><small>Cases</small><strong>{selectedRun.completed_cases}/{selectedRun.total_cases}</strong><p>{selectedRun.failed_cases} failed</p></article><article><small>Passed cases</small><strong>{selectedRun.passed_cases}</strong><p>At the configured thresholds</p></article><article><small>Overall pass rate</small><strong>{selectedRun.pass_rate == null ? '—' : `${Math.round(selectedRun.pass_rate * 100)}%`}</strong><p>Calculated from real cases</p></article></section>{Object.keys(selectedRun.aggregate_metrics).length > 0 && <section className="ef-metric-breakdown">{Object.entries(selectedRun.aggregate_metrics).map(([name, score]) => <article key={name}><div><strong>{metricInfo[name]?.label || name}</strong><span>{Math.round(Number(score) * 100)}%</span></div><p>{metricInfo[name]?.description}</p><div className="ef-progress"><i style={{ width: `${Math.round(Number(score) * 100)}%` }} /></div></article>)}</section>}<section className="ef-panel"><div className="ef-filter-row"><input aria-label="Search results" placeholder="Search questions or answers" value={search} onChange={event => setSearch(event.target.value)} /><select aria-label="Filter results" value={statusFilter} onChange={event => setStatusFilter(event.target.value)}><option value="">All statuses</option><option value="completed">Completed</option><option value="failed">Failed</option></select></div>{results.length === 0 ? <div className="ef-empty"><h3>No matching results</h3><p>Results appear incrementally while the backend processes cases.</p></div> : <div className="ef-results">{results.map(result => <details key={result.id} className={result.status === 'failed' ? 'failed' : 'completed'}><summary><span className={`ef-result-status ${result.status}`}>{result.status}</span><strong>{result.case_id}</strong><span>{result.question}</span></summary><div className="ef-result-detail">{result.error && <div className="ef-inline-warning"><strong>{result.failure_category || 'Evaluation failed'}:</strong> {result.error}</div>}<div className="ef-answer-grid"><div><small>Candidate / actual answer</small><p>{result.actual_answer || 'Not available'}</p></div><div><small>Reference answer</small><p>{result.reference_answer || 'Not provided'}</p></div></div><div><small>Context</small><p>{result.context || 'No context supplied; context-dependent metrics may be skipped.'}</p></div><div><small>Judge summary</small><p>{result.judge_summary || 'No judge summary available.'}</p></div>{result.metric_scores.length > 0 && <div className="ef-score-grid">{result.metric_scores.map(score => { const reason = score.details?.reason; const evaluationError = score.details?.status === 'evaluation_error' || score.score == null; const explanation = score.details?.explanation; const skipped = reason === 'missing_context' || reason === 'missing_expected_answer'; return <article key={score.name}><div><strong>{metricInfo[score.name]?.label || score.name}</strong><span className={evaluationError ? 'skipped' : skipped ? 'skipped' : score.passed ? 'passed' : 'failed'}>{evaluationError ? 'Evaluation error' : skipped ? 'Skipped' : score.passed ? 'Passed' : 'Below threshold'}</span></div><b>{evaluationError || score.score == null ? 'Unavailable' : `${Math.round(score.score * 100)}%`}</b><p>{evaluationError ? String(score.details?.error || 'The judge could not produce a valid score.') : skipped ? 'Required information was unavailable.' : explanation || metricInfo[score.name]?.description}</p></article> })}</div>}</div></details>)}</div>}</section></> : <section className="ef-panel"><div className="ef-panel-head"><div><p className="ef-eyebrow">Run history</p><h2>Select an experiment</h2></div></div><div className="ef-run-list">{runs.map(run => <button key={run.id} onClick={() => openRun(run)}><span><strong>{run.name}</strong><small>{run.dataset_name}</small></span><b className={`ef-status ${run.status}`}>{run.status}</b><span>{run.completed_cases}/{run.total_cases} cases</span><span>{run.pass_rate == null ? '—' : `${Math.round(run.pass_rate * 100)}%`}</span></button>)}</div>{runs.length === 0 && <div className="ef-empty"><h3>No experiments yet</h3><button className="ef-button primary" onClick={() => setPage('evaluations')}>Start an evaluation</button></div>}</section>}
          {comparison && <section className="ef-panel ef-comparison"><h2>Experiment comparison</h2>{Object.entries(comparison.metric_deltas).map(([metric, deltas]: [string, any]) => <div key={metric}><strong>{metricInfo[metric]?.label || metric}</strong>{Object.entries(deltas).map(([id, delta]: [string, any]) => <span key={id}>{Number(delta) >= 0 ? '+' : ''}{Math.round(Number(delta) * 100)} percentage points</span>)}</div>)}</section>}
        </>}

        {page === 'settings' && <div className="ef-settings"><section><div className="ef-panel-head"><div><p className="ef-eyebrow">AI provider</p><h2>Google Gemini</h2></div><span className={`ef-status ${provider?.connection_status === 'connection_successful' ? 'completed' : provider?.connection_status === 'connection_failed' ? 'failed' : 'queued'}`}>{provider?.connection_status === 'connection_successful' ? 'Connection verified' : provider?.connection_status === 'connection_failed' ? 'Connection failed' : 'Not tested'}</span></div><label>Gemini API key<div className="ef-password"><input type={showGeminiKey ? 'text' : 'password'} value={geminiKey} maxLength={4096} placeholder={provider?.configured ? 'Enter a replacement key' : 'Paste a server-side API key'} onChange={event => setGeminiKey(event.target.value)} /><button type="button" onClick={() => setShowGeminiKey(value => !value)}>{showGeminiKey ? 'Hide' : 'Show'}</button></div></label><p className="ef-help-text">The key is sent only to the backend, is never returned in full, and is not stored in browser storage. <a href="https://aistudio.google.com/app/apikey" target="_blank" rel="noreferrer">Get a Gemini API key</a>.</p><div className="ef-form-actions"><button className="ef-button danger" disabled={!provider?.configured} onClick={removeGemini}>Remove key</button><button className="ef-button secondary" disabled={!provider?.configured} onClick={testGemini}>Test connection</button><button className="ef-button primary" disabled={submitting || geminiKey.trim().length < 8} onClick={saveGemini}>{submitting ? 'Saving…' : 'Save key'}</button></div></section><section><div className="ef-panel-head"><div><p className="ef-eyebrow">Evaluation</p><h2>Judge configuration</h2></div></div><p className="ef-help-text">Choose candidate and judge models in the evaluation workflow. Existing-answer runs still require a judge with a configured Gemini provider for semantic metrics.</p><div className="ef-form-grid"><label>Default candidate model<select value={form.candidate_model} onChange={event => setForm({ ...form, candidate_model: event.target.value })}>{provider?.supported_models?.map((model: string) => <option key={model}>{model}</option>)}</select></label><label>Default judge model<select value={form.judge_model} onChange={event => setForm({ ...form, judge_model: event.target.value })}>{provider?.supported_models?.map((model: string) => <option key={model}>{model}</option>)}</select></label></div></section><section><div className="ef-panel-head"><div><p className="ef-eyebrow">Optional tracing</p><h2>LangSmith</h2></div><span className={`ef-status ${observability?.configured ? 'completed' : 'queued'}`}>{observability?.configured ? 'Configured' : 'Off'}</span></div><label className="ef-toggle"><input type="checkbox" checked={langsmithEnabled} onChange={event => setLangsmithEnabled(event.target.checked)} /><span>Enable LangSmith tracing</span></label><div className="ef-form-grid"><label>API key<div className="ef-password"><input type={showLangsmithKey ? 'text' : 'password'} value={langsmithKey} maxLength={4096} placeholder="Optional server-side key" onChange={event => setLangsmithKey(event.target.value)} /><button type="button" onClick={() => setShowLangsmithKey(value => !value)}>{showLangsmithKey ? 'Hide' : 'Show'}</button></div></label><label>Project<input value={langsmithProject} maxLength={200} onChange={event => setLangsmithProject(event.target.value)} /></label><label>Endpoint (optional)<input value={langsmithEndpoint} maxLength={500} placeholder="Custom endpoint" onChange={event => setLangsmithEndpoint(event.target.value)} /></label></div><p className="ef-help-text privacy">When enabled, LangChain may transmit prompts, answers, context, metadata, timing, token usage, and evaluation results to the configured service.</p><div className="ef-form-actions"><button className="ef-button danger" disabled={!observability?.configured} onClick={removeLangSmith}>Remove key</button><button className="ef-button secondary" disabled={!langsmithEnabled || !observability?.configured} onClick={testLangSmith}>Test connection</button><button className="ef-button primary" disabled={submitting} onClick={saveLangSmith}>Save settings</button></div></section></div>}
      </main>
    </div>
  </div>
}

