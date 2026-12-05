// API calls for the upload -> configure -> build -> chat flow.
const apiBaseUrl = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

function errorDetail(payload, status) {
  const detail = payload?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map((item) => item.msg?.replace(/^Value error, /, '')).filter(Boolean).join(' ')
  return detail?.message || `Request failed (${status}).`
}

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...options.headers },
    })
  } catch {
    throw new Error('Cannot reach the RAG API. Start the backend and try again.')
  }
  const payload = await response.json().catch(() => null)
  if (!response.ok) throw new Error(errorDetail(payload, response.status))
  return payload
}

// Reads a newline-delimited JSON stream and calls onEvent for each line.
async function streamNdjson(path, body, onEvent, signal) {
  let response
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    })
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error('Cannot reach the RAG API. Start the backend and try again.')
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new Error(errorDetail(payload, response.status))
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop()
    for (const line of lines) if (line.trim()) onEvent(JSON.parse(line))
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer))
}

export const getModels = () => request('/api/models')
export const pullModel = (name, onEvent) => streamNdjson('/api/models/pull', { name }, onEvent)

export const getWorkspaceOptions = () => request('/api/workspaces/options')
export const listWorkspaces = () => request('/api/workspaces')
export const getWorkspace = (id) => request(`/api/workspaces/${id}`)
export const deleteWorkspace = (id) => request(`/api/workspaces/${id}`, { method: 'DELETE' })
export const sourceUrl = (id) => `${apiBaseUrl}/api/workspaces/${id}/source`
export const previewChunks = (id, settings) => request(`/api/workspaces/${id}/chunk-preview`, { method: 'POST', body: JSON.stringify(settings) })
export const buildWorkspace = (id, settings) => request(`/api/workspaces/${id}/build`, { method: 'POST', body: JSON.stringify(settings) })
export const updateChatSettings = (id, settings) => request(`/api/workspaces/${id}/chat-settings`, { method: 'PUT', body: JSON.stringify(settings) })
export const getMessages = (id) => request(`/api/workspaces/${id}/messages`)
export const clearMessages = (id) => request(`/api/workspaces/${id}/messages`, { method: 'DELETE' })
export const streamChat = (id, body, onEvent, signal) => streamNdjson(`/api/workspaces/${id}/chat/stream`, body, onEvent, signal)

// Upload with progress (fetch has no upload progress events).
export function uploadDocument(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    const form = new FormData()
    form.append('file', file)
    xhr.open('POST', `${apiBaseUrl}/api/workspaces/upload`)
    xhr.upload.onprogress = (event) => event.lengthComputable && onProgress?.(Math.round((event.loaded / event.total) * 100))
    xhr.onerror = () => reject(new Error('Cannot reach the RAG API. Start the backend and try again.'))
    xhr.onload = () => {
      let payload = null
      try { payload = JSON.parse(xhr.responseText) } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(payload)
      else reject(new Error(errorDetail(payload, xhr.status)))
    }
    xhr.send(form)
  })
}

// Evaluation, compare and monitoring.
export const getEvaluation = (id) => request(`/api/workspaces/${id}/eval`)
export const generateQuestions = (id, body) => request(`/api/workspaces/${id}/eval/questions/generate`, { method: 'POST', body: JSON.stringify(body) })
export const addQuestion = (id, body) => request(`/api/workspaces/${id}/eval/questions`, { method: 'POST', body: JSON.stringify(body) })
export const deleteQuestion = (id, questionId) => request(`/api/workspaces/${id}/eval/questions/${questionId}`, { method: 'DELETE' })
export const clearQuestions = (id) => request(`/api/workspaces/${id}/eval/questions`, { method: 'DELETE' })
export const startEvaluation = (id, body) => request(`/api/workspaces/${id}/eval/runs`, { method: 'POST', body: JSON.stringify(body) })
export const getEvaluationRun = (id, runId) => request(`/api/workspaces/${id}/eval/runs/${runId}`)
export const deleteEvaluationRun = (id, runId) => request(`/api/workspaces/${id}/eval/runs/${runId}`, { method: 'DELETE' })
export const compareSetups = (id, body) => request(`/api/workspaces/${id}/compare`, { method: 'POST', body: JSON.stringify(body) })
export const getCompareHistory = (id) => request(`/api/workspaces/${id}/compare`)
export const getMonitoring = () => request('/api/monitoring')

// Vector databases (selectable per document, installed with pip like models are pulled with Ollama).
export const getVectorDbs = () => request('/api/vector-dbs')
export const testVectorDb = (name) => request(`/api/vector-dbs/${name}/test`, { method: 'POST' })
export const installVectorDb = (name, onEvent) => streamNdjson(`/api/vector-dbs/${name}/install`, {}, onEvent)
