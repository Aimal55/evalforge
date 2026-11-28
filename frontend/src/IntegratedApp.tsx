import { useEffect, useState } from 'react'
import { api, CaseResult, Dataset, ExperimentRun } from './api'
import DatasetLab from './App'

type Page = 'overview' | 'datasets' | 'evaluations' | 'experiments' | 'settings'

export default function IntegratedApp() {
  const [page, setPage] = useState<Page>('overview')
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [runs, setRuns] = useState<ExperimentRun[]>([])
  const [selectedRun, setSelectedRun] = useState<ExperimentRun | null>(null)
  const [results, setResults] = useState<CaseResult[]>([])
  const [provider, setProvider] = useState<{configured: boolean; provider: string; supported_models: string[]; masked: string | null; source: string; connection_status: string} | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [creating, setCreating] = useState(false)
  const [form, setForm] = useState({ name: 'Gemini baseline', dataset_id: '', mode: 'existing_answers' as 'existing_answers' | 'generate_and_evaluate', candidate_model: 'gemini-3.5-flash', judge_model: 'gemini-3.5-flash', candidate_prompt: 'Answer the question directly and accurately. Use the supplied context only when relevant.\n\nQuestion: {question}\nContext: {context}', threshold: 0.7 })
  const [comparison, setComparison] = useState<any>(null)
  const [statusFilter, setStatusFilter] = useState('')
  const [search, setSearch] = useState('')
  const [geminiKey, setGeminiKey] = useState('')
  const [showGeminiKey, setShowGeminiKey] = useState(false)
  const [observability, setObservability] = useState<{enabled: boolean; configured: boolean; masked: string | null; project: string; endpoint: string | null; connection_status: string; privacy_notice: string} | null>(null)
  const [langsmithKey, setLangsmithKey] = useState('')
  const [showLangsmithKey, setShowLangsmithKey] = useState(false)
  const [langsmithEnabled, setLangsmithEnabled] = useState(false)
  const [langsmithProject, setLangsmithProject] = useState('evalforge')
  const [langsmithEndpoint, setLangsmithEndpoint] = useState('')

  async function refresh() {
    try {
      const [datasetItems, runItems, providerInfo, observabilityInfo] = await Promise.all([api.datasets(), api.experiments(), api.provider(), api.observability()])
      setDatasets(datasetItems); setRuns(runItems); setProvider(providerInfo)
      setObservability(observabilityInfo)
      setLangsmithEnabled(observabilityInfo.enabled)
      setLangsmithProject(observabilityInfo.project)
      setLangsmithEndpoint(observabilityInfo.endpoint || '')
      if (!form.dataset_id && datasetItems[0]) setForm((value) => ({ ...value, dataset_id: datasetItems[0].id }))
    } catch (err) { setError((err as Error).message) }
  }

  useEffect(() => { refresh(); const timer = window.setInterval(refresh, 3000); return () => window.clearInterval(timer) }, [])

  async function openRun(run: ExperimentRun) {
    setSelectedRun(run)
    setPage('experiments')
    try { setResults(await api.results(run.id, statusFilter || undefined, search || undefined)) } catch (err) { setError((err as Error).message) }
  }

  useEffect(() => { if (selectedRun) api.results(selectedRun.id, statusFilter || undefined, search || undefined).then(setResults).catch((err) => setError(err.message)) }, [statusFilter, search])

  async function startRun(event: React.FormEvent) {
    event.preventDefault(); setError('')
    try {
      const run = await api.startExperiment({ ...form, metrics: ['answer_correctness', 'answer_relevance', 'faithfulness', 'context_relevance'] })
      setNotice(`Started experiment “${run.name}”`); setCreating(false); await refresh(); setSelectedRun(run); setPage('experiments')
    } catch (err) { setError((err as Error).message) }
  }

  async function retryRun(run: ExperimentRun) {
    try { await api.retry(run.id); setNotice('Retry started for failed cases'); await refresh(); }
    catch (err) { setError((err as Error).message) }
  }

  async function compare() {
    if (runs.length < 2) { setError('Start at least two experiments to compare them'); return }
    try { setComparison(await api.compare(runs.slice(0, 2).map((run) => run.id))); setNotice('Comparison updated using the first two experiments') }
    catch (err) { setError((err as Error).message) }
  }

  const completed = runs.filter((run) => run.status === 'completed').length

  async function saveGemini() {
    if (geminiKey.trim().length < 8) { setError('Enter a valid Gemini API key'); return }
    try {
      setProvider(await api.saveGeminiKey(geminiKey)); setGeminiKey(''); setShowGeminiKey(false)
      setNotice('Gemini API key saved securely on the server')
    } catch (err) { setError((err as Error).message) }
  }

  async function testGemini() {
    try {
      const result = await api.testGemini()
      if (result.status === 'connection_successful') setNotice(`Connection successful using ${result.model || 'Gemini'}`)
      else setError(`Connection failed: ${result.message}`)
      await refresh()
    } catch (err) { setError((err as Error).message) }
  }

  async function removeGemini() {
    try { setProvider(await api.removeGemini()); setGeminiKey(''); setNotice('Gemini API key removed') }
    catch (err) { setError((err as Error).message) }
  }

  async function saveLangSmith() {
    try {
      const body: {enabled: boolean; project: string; endpoint?: string; api_key?: string} = {
        enabled: langsmithEnabled,
        project: langsmithProject.trim() || 'evalforge',
        endpoint: langsmithEndpoint.trim() || undefined,
      }
      if (langsmithKey.trim()) body.api_key = langsmithKey.trim()
      await api.saveLangSmith(body); setLangsmithKey(''); setShowLangsmithKey(false)
      setNotice(langsmithEnabled ? 'LangSmith settings saved; tracing is opt-in' : 'LangSmith tracing disabled')
      await refresh()
    } catch (err) { setError((err as Error).message) }
  }

  async function testLangSmith() {
    try {
      const result = await api.testLangSmith()
      if (result.status === 'connection_successful') setNotice('LangSmith connection verified')
      else setError(`LangSmith connection failed: ${result.message}`)
      await refresh()
    } catch (err) { setError((err as Error).message) }
  }

  async function removeLangSmith() {
    try { await api.removeLangSmith(); setLangsmithKey(''); setLangsmithEnabled(false); setNotice('LangSmith API key removed and tracing disabled'); await refresh() }
    catch (err) { setError((err as Error).message) }
  }

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark">E</span><span>EvalForge</span></div>
      <nav>
        {(['overview', 'datasets', 'evaluations', 'experiments', 'settings'] as Page[]).map((item) =>
          <button key={item} className={`nav-item ${page === item ? 'active' : ''}`} onClick={() => setPage(item)}>{item[0].toUpperCase() + item.slice(1)}</button>)}
      </nav>
    </aside>
    <main>
      {error && <div className="alert error"><span>{error}</span><button onClick={() => setError('')}>×</button></div>}
      {notice && <div className="alert success"><span>{notice}</span><button onClick={() => setNotice('')}>×</button></div>}

      {page === 'datasets' && <div className="full-page"><DatasetLab /></div>}

      {page === 'overview' && <>
        <header className="topbar"><div><p className="eyebrow">Workspace overview</p><h1>Evaluations overview</h1></div><button className="primary" onClick={() => setPage('evaluations')}>+ New evaluation</button></header>
        <section className="metric-grid">
          <article><small>Datasets</small><strong>{datasets.length}</strong><p>SQLite-persisted collections</p></article>
          <article><small>Experiments</small><strong>{runs.length}</strong><p>{completed} completed</p></article>
          <article><small>Latest pass rate</small><strong>{runs[0]?.pass_rate == null ? '—' : `${Math.round(runs[0].pass_rate * 100)}%`}</strong><p>{runs[0] ? 'Real run result' : 'No real runs yet'}</p></article>
          <article><small>Gemini</small><strong>{provider?.configured ? 'Configured' : 'Not configured'}</strong><p>{observability?.configured ? 'LangSmith enabled' : 'LangSmith optional'}</p></article>
        </section>
        <section className="cases-panel"><div className="panel-heading"><div><p className="eyebrow">Recent activity</p><h2>Experiment history</h2></div></div>{runs.length === 0 ? <div className="empty cases-empty"><strong>No real experiments yet</strong><p>Create an evaluation to produce backend-backed results.</p></div> : <div className="table"><div className="table-head"><span>Name</span><span>Dataset</span><span>Status</span><span></span></div>{runs.map((run) => <div className="table-row" key={run.id}><strong>{run.name}</strong><span>{run.dataset_name}</span><span>{run.status} · {run.progress}%</span><span className="row-actions"><button onClick={() => openRun(run)}>View</button></span></div>)}</div>}</section>
      </>}

      {page === 'evaluations' && <>
        <header className="topbar"><div><p className="eyebrow">Run configuration</p><h1>Start an evaluation</h1></div></header>
        <section className="cases-panel"><form className="form-grid wide" onSubmit={startRun}>
          <label>Name *<input required value={form.name} onChange={(event) => setForm({ ...form, name: event.target.value })} /></label>
          <label>Dataset *<select value={form.dataset_id} onChange={(event) => setForm({ ...form, dataset_id: event.target.value })}>{datasets.map((dataset) => <option key={dataset.id} value={dataset.id}>{dataset.name} ({dataset.case_count})</option>)}</select></label>
          <label>Workflow<select value={form.mode} onChange={(event) => setForm({ ...form, mode: event.target.value as any })}><option value="existing_answers">Evaluate existing actual answers</option><option value="generate_and_evaluate">Generate answers, then evaluate</option></select></label>
          <label>Candidate model<select value={form.candidate_model} onChange={(event) => setForm({ ...form, candidate_model: event.target.value })}>{provider?.supported_models.map((model) => <option key={model}>{model}</option>)}</select></label>
          <label>Judge model<select value={form.judge_model} onChange={(event) => setForm({ ...form, judge_model: event.target.value })}>{provider?.supported_models.map((model) => <option key={model}>{model}</option>)}</select></label>
          <label>Pass threshold<input type="number" min="0" max="1" step="0.05" value={form.threshold} onChange={(event) => setForm({ ...form, threshold: Number(event.target.value) })} /></label>
          {form.mode === 'generate_and_evaluate' && <label className="span-two">Candidate prompt<textarea rows={7} value={form.candidate_prompt} onChange={(event) => setForm({ ...form, candidate_prompt: event.target.value })} /></label>}
          <div className="span-two form-actions"><button className="primary" disabled={!form.dataset_id}>Start evaluation</button></div>
        </form></section>
      </>}

      {page === 'experiments' && <>
        <header className="topbar"><div><p className="eyebrow">Experiments</p><h1>{selectedRun?.name || 'Experiment results'}</h1></div><div className="actions"><button className="secondary" onClick={compare}>Compare first two</button>{selectedRun && <button className="secondary" onClick={() => retryRun(selectedRun)}>Retry failed</button>}</div></header>
        {comparison && <section className="comparison"><h2>Fair comparison</h2><p>Same dataset and metric definitions are required.</p>{Object.entries(comparison.metric_deltas).map(([metric, deltas]: [string, any]) => <div className="metric-delta" key={metric}><strong>{metric}</strong>{Object.entries(deltas).map(([id, delta]: [string, any]) => <span key={id}>{delta >= 0 ? '+' : ''}{delta}</span>)}</div>)}{comparison.regressions.map((item: any, index: number) => <p className="regression" key={index}>Regression: {item.metric} changed by {item.delta}</p>)}</section>}
        {selectedRun ? <>
          <section className="metric-grid"><article><small>Status</small><strong>{selectedRun.status}</strong><p>{selectedRun.progress}% complete</p></article><article><small>Passed cases</small><strong>{selectedRun.passed_cases}</strong><p>{selectedRun.failed_cases} failed</p></article><article><small>Pass rate</small><strong>{selectedRun.pass_rate == null ? '—' : `${Math.round(selectedRun.pass_rate * 100)}%`}</strong><p>Threshold-based pass rate</p></article><article><small>Dataset</small><strong>{selectedRun.dataset_name}</strong><p>{selectedRun.total_cases} total cases</p></article></section>
          <section className="cases-panel"><div className="filter-row"><input placeholder="Search questions or answers" value={search} onChange={(event) => setSearch(event.target.value)} /><select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}><option value="">All statuses</option><option value="completed">Completed</option><option value="failed">Failed</option></select><a className="secondary" href={`http://127.0.0.1:8000/api/v1/experiments/${selectedRun.id}/export?format=json`}>Export JSON</a><a className="secondary" href={`http://127.0.0.1:8000/api/v1/experiments/${selectedRun.id}/export?format=csv`}>Export CSV</a></div>{results.length === 0 ? <div className="empty cases-empty"><strong>No matching results</strong><p>Results appear incrementally as cases finish.</p></div> : <div className="results-list">{results.map((result) => <details key={result.id}><summary><strong>{result.case_id}</strong><span>{result.status}</span><span>{result.question}</span></summary><div className="result-detail"><label>Actual answer<p>{result.actual_answer || 'Not available'}</p></label><label>Reference answer<p>{result.reference_answer || 'Not provided'}</p></label><label>Context<p>{result.context || 'Not provided'}</p></label><label>Judge summary<p>{result.judge_summary || result.error || 'No judge summary'}</p></label><div className="score-grid">{result.metric_scores.map((score) => <article key={score.name}><strong>{score.name}</strong><span>{score.score == null ? 'Unavailable' : `${Math.round(score.score * 100)}%`}</span><small>{score.score == null ? 'Evaluation error' : score.passed ? 'Passed' : 'Below threshold'}</small></article>)}</div>{result.latency_ms != null && <p>Latency: {Math.round(result.latency_ms)} ms</p>}{Object.keys(result.token_usage).length > 0 && <p>Tokens: {JSON.stringify(result.token_usage)}</p>}</div></details>)}</div>}</section>
        </> : <section className="cases-panel"><div className="table">{runs.map((run) => <div className="table-row" key={run.id}><strong>{run.name}</strong><span>{run.dataset_name}</span><span>{run.status} · {run.progress}%</span><span className="row-actions"><button onClick={() => openRun(run)}>View</button></span></div>)}</div></section>}
      </>}

      {page === 'settings' && <>
        <header className="topbar"><div><p className="eyebrow">Configuration</p><h1>Settings</h1></div></header>
        <section className="settings-section"><h2>AI Provider</h2><div className="provider-card">
          <div className="provider-heading"><div><strong>Google Gemini</strong><p>{provider?.configured ? `Status: Configured${provider.masked ? ` · ${provider.masked}` : ''}` : 'Status: Not configured'}</p></div><span className={`status-pill ${provider?.configured ? 'on' : ''}`}>{provider?.connection_status === 'connection_successful' ? 'Connection successful' : provider?.connection_status === 'connection_failed' ? 'Connection failed' : 'Not tested'}</span></div>
          <label>Gemini API key<div className="password-row"><input type={showGeminiKey ? 'text' : 'password'} value={geminiKey} maxLength={4096} placeholder={provider?.configured ? 'Enter a replacement key' : 'Paste a server-side API key'} onChange={(event) => setGeminiKey(event.target.value)} /><button type="button" className="secondary" onClick={() => setShowGeminiKey((value) => !value)}>{showGeminiKey ? 'Hide' : 'Show'}</button></div></label>
          <p className="help">Get a key at <a href="https://aistudio.google.com/app/apikey" target="_blank" rel="noreferrer">Google AI Studio</a>. The key is sent only in the save-key request and remains on the server.</p>
          <div className="form-actions"><button className="secondary danger-outline" disabled={!provider?.configured} onClick={removeGemini}>Remove Key</button><button className="secondary" disabled={!provider?.configured} onClick={testGemini}>Test Connection</button><button className="primary" onClick={saveGemini}>Save Key</button></div>
        </div></section>
        <section className="settings-section"><h2>Observability</h2><div className="provider-card">
          <div className="provider-heading"><div><strong>LangSmith</strong><p>{observability?.configured ? `Status: Configured${observability.masked ? ` · ${observability.masked}` : ''}` : 'Status: Not configured'}</p></div><span className={`status-pill ${observability?.configured ? 'on' : ''}`}>{observability?.connection_status === 'connection_successful' ? 'Connection successful' : observability?.connection_status === 'connection_failed' ? 'Connection failed' : 'Off / not tested'}</span></div>
          <label className="toggle-row"><input type="checkbox" checked={langsmithEnabled} onChange={(event) => setLangsmithEnabled(event.target.checked)} /><span>Enable LangSmith tracing</span></label>
          <div className="form-grid"><label>LangSmith API key<div className="password-row"><input type={showLangsmithKey ? 'text' : 'password'} value={langsmithKey} maxLength={4096} placeholder={observability?.configured ? 'Enter a replacement key' : 'Optional server-side key'} onChange={(event) => setLangsmithKey(event.target.value)} /><button type="button" className="secondary" onClick={() => setShowLangsmithKey((value) => !value)}>{showLangsmithKey ? 'Hide' : 'Show'}</button></div></label><label>Project<input value={langsmithProject} maxLength={200} onChange={(event) => setLangsmithProject(event.target.value)} /></label><label className="span-two">Endpoint (optional)<input value={langsmithEndpoint} maxLength={500} placeholder="Use only for a custom LangSmith deployment" onChange={(event) => setLangsmithEndpoint(event.target.value)} /></label></div>
          <p className="privacy">{observability?.privacy_notice}</p>
          <div className="form-actions"><button className="secondary danger-outline" disabled={!observability?.configured} onClick={removeLangSmith}>Remove Key</button><button className="secondary" disabled={!langsmithEnabled || !observability?.configured} onClick={testLangSmith}>Test Connection</button><button className="primary" onClick={saveLangSmith}>Save</button></div>
        </div></section>
      </>}
    </main>
  </div>
}
