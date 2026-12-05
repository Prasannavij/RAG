// The old single-collection endpoints (Knowledge Base, RAG Playground, Configuration) were removed.
// Everything else lives in workspacesApi.js.
const apiBaseUrl = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

export async function getHealth() {
  let response
  try {
    response = await fetch(`${apiBaseUrl}/api/health`)
  } catch {
    throw new Error('Cannot reach the RAG API. Start the backend and try again.')
  }
  if (!response.ok) throw new Error(`Request failed (${response.status}).`)
  return response.json()
}
