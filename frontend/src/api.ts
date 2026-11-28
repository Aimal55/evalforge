const API = 'http://127.0.0.1:8000'

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, options)
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const body = await response.json()
      message = typeof body.detail === 'string' ? body.detail : message
    } catch {}
    throw new Error(message)
  }
  if (response.status === 204) return undefined as T
  return response.json()
}

export type Dataset = {
  id: string
  name: string
  description?: string | null
  case_count: number
  created_at: string
  updated_at: string
}

export type TestCase = {
  id: string
  question: string
  expected_answer?: string | null
  context?: string | null
  actual_answer?: string | null
  metadata: Record<string, unknown>
  created_at: string
  updated_at: string
}

export type ImportPreview = {
  filename: string
  format: string
  total_rows: number
  valid_rows: number
  invalid_rows: number
  rows: TestCase[]
  errors: { row: number; errors: string[] }[]
}

export type ExperimentRun = {
  id: string
  name: string
  dataset_id: string
  dataset_name: string
  mode: 'existing_answers' | 'generate_and_evaluate'
  status: 'queued' | 'running' | 'completed' | 'failed'
  progress: number
  total_cases: number
  completed_cases: number
  failed_cases: number
  passed_cases: number
  aggregate_metrics: Record<string, number>
  pass_rate?: number | null
  configuration: Record<string, unknown>
  error?: string | null
  created_at: string
  started_at?: string | null
  completed_at?: string | null
}

export type CaseResult = {
  id: string
  run_id: string
  dataset_id: string
  case_id: string
  question: string
  reference_answer?: string | null
  context?: string | null
  actual_answer?: string | null
  metric_scores: { name: string; score: number | null; passed: boolean | null; details: Record<string, unknown> }[]
  judge_summary?: string | null
  status: 'completed' | 'failed'
  error?: string | null
  failure_category?: string | null
  latency_ms?: number | null
  token_usage: Record<string, unknown>
  model?: string | null
  prompt?: string | null
  created_at: string
}

export const api = {
  datasets: () => request<Dataset[]>('/api/v1/datasets'),
  createDataset: (name: string, description?: string) => request<Dataset>('/api/v1/datasets', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name, description }),
  }),
  deleteDataset: (id: string) => request<void>(`/api/v1/datasets/${id}`, { method: 'DELETE' }),
  loadSample: () => request<Dataset>('/api/v1/datasets/load-sample', { method: 'POST' }),
  cases: (id: string) => request<TestCase[]>(`/api/v1/datasets/${id}/cases`),
  createCase: (id: string, body: Partial<TestCase>) => request<TestCase>(`/api/v1/datasets/${id}/cases`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }),
  updateCase: (datasetId: string, caseId: string, body: Partial<TestCase>) => request<TestCase>(`/api/v1/datasets/${datasetId}/cases/${caseId}`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }),
  deleteCase: (datasetId: string, caseId: string) => request<void>(`/api/v1/datasets/${datasetId}/cases/${caseId}`, { method: 'DELETE' }),
  preview: async (file: File) => {
    const form = new FormData(); form.append('file', file)
    return request<ImportPreview>('/api/v1/datasets/import/preview', { method: 'POST', body: form })
  },
  startExperiment: (body: { name: string; dataset_id: string; mode: 'existing_answers' | 'generate_and_evaluate'; candidate_model: string; judge_model: string; candidate_prompt: string; threshold: number; metrics: string[] }) => request<ExperimentRun>('/api/v1/experiments', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }),
  experiments: () => request<ExperimentRun[]>('/api/v1/experiments'),
  experiment: (id: string) => request<ExperimentRun>(`/api/v1/experiments/${id}`),
  results: (id: string, status?: string, search?: string) => {
    const params = new URLSearchParams()
    if (status) params.set('status', status)
    if (search) params.set('search', search)
    return request<CaseResult[]>(`/api/v1/experiments/${id}/results${params.size ? `?${params}` : ''}`)
  },
  retry: (id: string) => request<ExperimentRun>(`/api/v1/experiments/${id}/retry`, { method: 'POST' }),
  compare: (runIds: string[]) => request<any>('/api/v1/experiments/compare', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(runIds),
  }),
  provider: () => request<{ configured: boolean; provider: string; supported_models: string[]; masked: string | null; source: string; connection_status: string }>('/api/v1/settings/provider'),
  saveGeminiKey: (value: string) => request<any>('/api/v1/settings/provider/gemini', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ value }),
  }),
  testGemini: () => request<{ status: string; message: string; model?: string }>('/api/v1/settings/provider/gemini/test', { method: 'POST' }),
  removeGemini: () => request<any>('/api/v1/settings/provider/gemini', { method: 'DELETE' }),
  observability: () => request<{ enabled: boolean; configured: boolean; masked: string | null; project: string; endpoint: string | null; connection_status: string; privacy_notice: string }>('/api/v1/settings/observability'),
  saveLangSmith: (body: { enabled: boolean; api_key?: string; project: string; endpoint?: string }) => request<any>('/api/v1/settings/observability/langsmith', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }),
  testLangSmith: () => request<{ status: string; message: string }>('/api/v1/settings/observability/langsmith/test', { method: 'POST' }),
  removeLangSmith: () => request<any>('/api/v1/settings/observability/langsmith', { method: 'DELETE' }),
  import: async (datasetId: string, file: File) => {
    const form = new FormData(); form.append('file', file)
    return request<{ imported: number; skipped: number; errors: { row: number; errors: string[] }[] }>(`/api/v1/datasets/${datasetId}/import`, { method: 'POST', body: form })
  },
}
