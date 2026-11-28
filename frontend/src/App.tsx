import { FormEvent, useEffect, useState } from 'react'
import { api, Dataset, ImportPreview, TestCase } from './api'

const blankCase = { id: '', question: '', expected_answer: '', context: '', actual_answer: '', metadata: '{}' }

export default function App() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [cases, setCases] = useState<TestCase[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [showCreate, setShowCreate] = useState(false)
  const [datasetName, setDatasetName] = useState('')
  const [datasetDescription, setDatasetDescription] = useState('')
  const [editor, setEditor] = useState<TestCase | null>(null)
  const [editorOpen, setEditorOpen] = useState(false)
  const [form, setForm] = useState(blankCase)
  const [preview, setPreview] = useState<ImportPreview | null>(null)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewing, setPreviewing] = useState(false)

  async function refreshDatasets(selectId?: string) {
    setLoading(true); setError('')
    try {
      const items = await api.datasets()
      setDatasets(items)
      if (selectId) setSelectedId(selectId)
      else if (!items.some((item) => item.id === selectedId)) setSelectedId(items[0]?.id ?? null)
    } catch (err) { setError((err as Error).message) }
    finally { setLoading(false) }
  }

  async function refreshCases(id: string) {
    setError('')
    try { setCases(await api.cases(id)) }
    catch (err) { setError((err as Error).message) }
  }

  useEffect(() => { refreshDatasets() }, [])
  useEffect(() => { if (selectedId) refreshCases(selectedId); else setCases([]) }, [selectedId])

  async function createDataset(event: FormEvent) {
    event.preventDefault()
    try {
      const created = await api.createDataset(datasetName, datasetDescription)
      setShowCreate(false); setDatasetName(''); setDatasetDescription('')
      setNotice(`Created dataset “${created.name}”`)
      await refreshDatasets(created.id)
    } catch (err) { setError((err as Error).message) }
  }

  async function deleteDataset(dataset: Dataset) {
    if (!confirm(`Delete “${dataset.name}” and all of its test cases?`)) return
    try { await api.deleteDataset(dataset.id); setNotice(`Deleted “${dataset.name}”`); await refreshDatasets() }
    catch (err) { setError((err as Error).message) }
  }

  async function loadSample() {
    try { const dataset = await api.loadSample(); setNotice('Loaded the sample RAG dataset'); await refreshDatasets(dataset.id) }
    catch (err) { setError((err as Error).message) }
  }

  function openEditor(testCase?: TestCase) {
    setEditorOpen(true)
    if (testCase) {
      setEditor(testCase)
      setForm({ id: testCase.id, question: testCase.question, expected_answer: testCase.expected_answer ?? '', context: testCase.context ?? '', actual_answer: testCase.actual_answer ?? '', metadata: JSON.stringify(testCase.metadata, null, 2) })
    } else {
      setEditor(null); setForm(blankCase)
    }
  }

  async function submitCase(event: FormEvent) {
    event.preventDefault(); if (!selectedId) return
    let metadata: Record<string, unknown>
    try { metadata = form.metadata.trim() ? JSON.parse(form.metadata) : {} }
    catch { setError('Metadata must be valid JSON object'); return }
    if (typeof metadata !== 'object' || Array.isArray(metadata)) { setError('Metadata must be a JSON object'); return }
    const body = { question: form.question, expected_answer: form.expected_answer || null, context: form.context || null, actual_answer: form.actual_answer || null, metadata }
    try {
      if (editor) await api.updateCase(selectedId, editor.id, body)
      else await api.createCase(selectedId, { id: form.id || undefined, ...body })
      setEditor(null); setEditorOpen(false); setForm(blankCase); setNotice(editor ? 'Test case updated' : 'Test case added')
      await refreshCases(selectedId); await refreshDatasets(selectedId)
    } catch (err) { setError((err as Error).message) }
  }

  async function deleteCase(testCase: TestCase) {
    if (!selectedId || !confirm(`Delete test case “${testCase.id}”?`)) return
    try { await api.deleteCase(selectedId, testCase.id); setNotice('Test case deleted'); await refreshCases(selectedId); await refreshDatasets(selectedId) }
    catch (err) { setError((err as Error).message) }
  }

  async function previewFile(file: File) {
    setSelectedFile(file); setPreview(null); setPreviewing(true); setError('')
    try { setPreview(await api.preview(file)) }
    catch (err) { setError((err as Error).message) }
    finally { setPreviewing(false) }
  }

  async function importFile() {
    if (!selectedId || !selectedFile) return
    try {
      const result = await api.import(selectedId, selectedFile)
      setNotice(`Imported ${result.imported} row${result.imported === 1 ? '' : 's'}${result.skipped ? `; skipped ${result.skipped}` : ''}`)
      setPreview(null); setSelectedFile(null); await refreshCases(selectedId); await refreshDatasets(selectedId)
    } catch (err) { setError((err as Error).message) }
  }

  const selected = datasets.find((item) => item.id === selectedId)

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand"><span className="brand-mark">E</span><span>EvalForge</span></div>
        <nav><button className="nav-item">Dashboard</button><button className="nav-item active">Datasets</button><button className="nav-item">Experiments</button></nav>
      </aside>
      <main>
        <header className="topbar"><div><p className="eyebrow">Workspace</p><h1>Dataset Lab</h1></div><button className="primary" onClick={() => setShowCreate(true)}>+ New dataset</button></header>
        {error && <div className="alert error"><span>{error}</span><button onClick={() => setError('')}>×</button></div>}
        {notice && <div className="alert success"><span>{notice}</span><button onClick={() => setNotice('')}>×</button></div>}
        <section className="dataset-layout">
          <aside className="dataset-list">
            <div className="section-heading"><h2>Datasets</h2><button className="text-button" onClick={loadSample}>Load sample</button></div>
            {loading ? <div className="skeleton">Loading datasets…</div> : datasets.length === 0 ? <div className="empty"><strong>No datasets yet</strong><p>Create one or load the sample RAG dataset.</p></div> : datasets.map((dataset) => (
              <button key={dataset.id} className={`dataset-card ${dataset.id === selectedId ? 'selected' : ''}`} onClick={() => setSelectedId(dataset.id)}>
                <span><strong>{dataset.name}</strong><small>{dataset.case_count} test case{dataset.case_count === 1 ? '' : 's'}</small></span>
                <span className="delete-icon" role="button" title="Delete dataset" onClick={(event) => { event.stopPropagation(); deleteDataset(dataset) }}>×</span>
              </button>
            ))}
          </aside>
          <section className="cases-panel">
            {selected ? <>
              <div className="panel-heading"><div><p className="eyebrow">Selected dataset</p><h2>{selected.name}</h2>{selected.description && <p>{selected.description}</p>}</div><div className="actions"><label className="secondary file-button">Upload CSV / JSONL<input type="file" accept=".csv,.jsonl" onChange={(event) => event.target.files?.[0] && previewFile(event.target.files[0])} /></label><button className="primary" onClick={() => openEditor()}>+ Add test case</button></div></div>
              {preview && <div className="preview"><div className="preview-heading"><div><strong>Import preview</strong><p>{preview.filename} · {preview.valid_rows} valid · {preview.invalid_rows} invalid</p></div><button className="primary" disabled={!preview.valid_rows || previewing} onClick={importFile}>Import {preview.valid_rows} rows</button></div>{preview.errors.length > 0 && <div className="validation"><strong>Row-specific validation</strong>{preview.errors.map((item) => <div key={item.row}><span>Row {item.row}</span> {item.errors.join('; ')}</div>)}</div>}<div className="preview-table">{preview.rows.slice(0, 5).map((row) => <div key={row.id ?? row.question}><strong>{row.id || 'Auto ID'}</strong><span>{row.question}</span></div>)}</div></div>}
              {editorOpen ? <div className="case-editor"><h3>{editor ? 'Edit test case' : 'Add test case'}</h3><form onSubmit={submitCase}><div className="form-grid"><label>ID <input value={form.id} disabled={!!editor} onChange={(event) => setForm({ ...form, id: event.target.value })} placeholder="Optional; auto-generated" /></label><label>Question *<textarea required value={form.question} onChange={(event) => setForm({ ...form, question: event.target.value })} /></label><label>Expected answer<textarea value={form.expected_answer} onChange={(event) => setForm({ ...form, expected_answer: event.target.value })} /></label><label>Context<textarea value={form.context} onChange={(event) => setForm({ ...form, context: event.target.value })} /></label><label>Actual answer<textarea value={form.actual_answer} onChange={(event) => setForm({ ...form, actual_answer: event.target.value })} /></label><label>Metadata JSON<textarea value={form.metadata} onChange={(event) => setForm({ ...form, metadata: event.target.value })} /></label></div><div className="form-actions"><button type="button" className="secondary" onClick={() => { setEditorOpen(false); setForm(blankCase) }}>Cancel</button><button className="primary">Save test case</button></div></form></div> : null}
              {cases.length === 0 ? <div className="empty cases-empty"><strong>No test cases</strong><p>Add a case manually or upload a CSV/JSONL file.</p></div> : <div className="table"><div className="table-head"><span>ID</span><span>Question</span><span>Expected answer</span><span></span></div>{cases.map((testCase) => <div className="table-row" key={testCase.id}><strong>{testCase.id}</strong><span>{testCase.question}</span><span>{testCase.expected_answer || '—'}</span><span className="row-actions"><button onClick={() => openEditor(testCase)}>Edit</button><button className="danger" onClick={() => deleteCase(testCase)}>Delete</button></span></div>)}</div>}
            </> : <div className="empty cases-empty"><strong>Select or create a dataset</strong><p>Datasets keep test cases for future evaluation runs.</p></div>}
          </section>
        </section>
      </main>
      {showCreate && <div className="modal-backdrop" onMouseDown={() => setShowCreate(false)}><div className="modal" onMouseDown={(event) => event.stopPropagation()}><h2>Create dataset</h2><form onSubmit={createDataset}><label>Name *<input required maxLength={200} value={datasetName} onChange={(event) => setDatasetName(event.target.value)} /></label><label>Description<textarea maxLength={2000} value={datasetDescription} onChange={(event) => setDatasetDescription(event.target.value)} /></label><div className="form-actions"><button type="button" className="secondary" onClick={() => setShowCreate(false)}>Cancel</button><button className="primary">Create dataset</button></div></form></div></div>}
    </div>
  )
}
