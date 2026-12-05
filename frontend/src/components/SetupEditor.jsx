import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { getVectorDbs, listWorkspaces } from '../workspacesApi.js'
import { cx } from '../utils/format.js'

const short = (name) => (name || '').replace(':latest', '')

// Keeps the saved spelling of the current model (e.g. "nomic-embed-text" vs "nomic-embed-text:latest")
// so choosing it does not count as a change.
function ModelSelect({ models = [], value, onChange }) {
  const listed = models.some((m) => short(m.name) === short(value))
  return <select className="input select-input" value={value} onChange={(e) => onChange(e.target.value)}>
    {!listed && <option value={value}>{short(value)} (not installed)</option>}
    {models.map((m) => <option key={m.name} value={short(m.name) === short(value) ? value : m.name}>{m.display_name}</option>)}
  </select>
}

// Not-installed stores are listed but disabled, so it is clear what else exists.
function StoreSelect({ stores, value, onChange }) {
  const list = stores?.length ? stores : [{ key: value || 'chroma', name: value || 'ChromaDB', installed: true }]
  return <select className="input select-input" value={value || 'chroma'} onChange={(e) => onChange(e.target.value)}>
    {list.map((s) => <option key={s.key} value={s.key} disabled={!s.installed && s.key !== value}>{s.name}{s.installed ? '' : ' (not installed)'}</option>)}
  </select>
}

// The settings a setup can change. Index-time ones need their own index (built once, then reused).
export const SETUP_KEYS = ['embedding_model', 'chunk_size', 'chunk_overlap', 'vector_db', 'llm_model', 'top_k', 'rerank', 'rerank_top_n', 'similarity_threshold', 'temperature']
const INDEX_KEYS = ['embedding_model', 'chunk_size', 'chunk_overlap', 'vector_db']

// Only send what differs from the document's current settings.
export function setupDiff(setup, base) {
  return Object.fromEntries(SETUP_KEYS.filter((key) => setup[key] !== base[key]).map((key) => [key, setup[key]]))
}

export function setupProblem(setup) {
  if (setup.rerank && setup.rerank_top_n > setup.top_k) return 'Keep after rerank must not be more than top-k.'
  if (setup.chunk_overlap > Math.floor(setup.chunk_size / 2)) return 'Overlap must be at most half the chunk size.'
  return ''
}

// One column of settings, used by Evaluation and Compare. Changed values are highlighted.
export function SetupEditor({ title, value, base, models, stores, onChange, tone = 'a' }) {
  const set = (key, next) => onChange({ ...value, [key]: next })
  const number = (key) => (event) => event.target.value !== '' && set(key, Number(event.target.value))
  const changed = (key) => base && value[key] !== base[key]
  const needsIndex = base && INDEX_KEYS.some(changed)
  const row = (key, label, control) => <label className={cx('ev-setting', changed(key) && 'ev-changed')}>
    <span>{label}</span>{control}
  </label>
  const problem = setupProblem(value)

  return <div className={`ev-setup ev-setup-${tone}`}>
    <div className="ev-setup-title"><span className="ev-letter">{tone.toUpperCase()}</span>{title}</div>
    <div className="ev-setup-group">Index</div>
    {row('embedding_model', 'Embedding model', <ModelSelect models={models?.embeddings} value={value.embedding_model} onChange={(next) => set('embedding_model', next)} />)}
    <div className="ev-setting-pair">
      {row('chunk_size', 'Chunk size', <input className="input" type="number" min="100" max="4000" step="50" value={value.chunk_size} onChange={number('chunk_size')} />)}
      {row('chunk_overlap', 'Overlap', <input className="input" type="number" min="0" max={Math.floor(value.chunk_size / 2)} step="10" value={value.chunk_overlap} onChange={number('chunk_overlap')} />)}
    </div>
    {row('vector_db', 'Vector database', <StoreSelect stores={stores} value={value.vector_db} onChange={(next) => set('vector_db', next)} />)}
    <div className="ev-setup-group">Answering</div>
    {row('llm_model', 'LLM', <ModelSelect models={models?.llms} value={value.llm_model} onChange={(next) => set('llm_model', next)} />)}
    <div className="ev-setting-pair">
      {row('top_k', 'Top-k', <input className="input" type="number" min="1" max="20" value={value.top_k} onChange={number('top_k')} />)}
      {row('similarity_threshold', 'Min similarity', <input className="input" type="number" min="0" max="1" step="0.05" value={value.similarity_threshold} onChange={number('similarity_threshold')} />)}
    </div>
    <div className="ev-setting-pair">
      {row('rerank', 'Rerank', <select className="input select-input" value={value.rerank ? 'on' : 'off'} onChange={(e) => set('rerank', e.target.value === 'on')}>
        <option value="on">On</option><option value="off">Off</option>
      </select>)}
      {row('rerank_top_n', 'Keep after rerank', <input className="input" type="number" min="1" max={value.top_k} value={value.rerank_top_n} disabled={!value.rerank} onChange={number('rerank_top_n')} />)}
    </div>
    {row('temperature', `Temperature ${Number(value.temperature).toFixed(1)}`, <input className="wf-range" type="range" min="0" max="1.5" step="0.1" value={value.temperature} onChange={(e) => set('temperature', Number(e.target.value))} />)}
    {problem && <p className="wf-note wf-warn">{problem}</p>}
    {!problem && needsIndex && <p className="wf-note">Different index settings: a separate index is built for this setup the first time (the document's own index is not changed), then reused.</p>}
  </div>
}

// The vector databases and whether each is installed (for the store dropdown).
export function useVectorDbs() {
  const [stores, setStores] = useState(null)
  useEffect(() => { getVectorDbs().then((data) => setStores(data.stores)).catch(() => {}) }, [])
  return stores
}

// Picks one indexed document. The choice is kept in ?doc= so links from the chat page work.
export function useReadyDocuments() {
  const [params, setParams] = useSearchParams()
  const [documents, setDocuments] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    listWorkspaces().then((all) => setDocuments(all.filter((d) => d.status === 'ready'))).catch((e) => setError(e.message))
  }, [])
  const requested = params.get('doc')
  const selected = documents?.find((d) => d.id === requested) || documents?.[0] || null
  const select = (id) => setParams(id ? { doc: id } : {}, { replace: true })
  return { documents, selected, select, error }
}

export function DocumentSelect({ documents, selected, onSelect }) {
  return <label className="ev-doc-select">
    <span>Document</span>
    <select className="input select-input" value={selected?.id || ''} onChange={(e) => onSelect(e.target.value)}>
      {documents.map((d) => <option key={d.id} value={d.id}>{d.file_name} · {d.index?.chunk_count} chunks</option>)}
    </select>
  </label>
}
