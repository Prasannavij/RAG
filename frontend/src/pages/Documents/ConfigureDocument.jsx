import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useOutletContext, useParams } from 'react-router-dom'
import { AlertTriangle, ArrowLeft, Boxes, Cpu, Database, Hammer, Layers, MessageSquareText, Scissors } from 'lucide-react'
import {
  buildWorkspace, getModels, getWorkspace, getWorkspaceOptions, previewChunks,
} from '../../workspacesApi.js'
import { Badge, Button, Card, Field, PageHeading, ProgressBar, SelectInput } from '../../components/ui.jsx'
import FlowSteps from '../../components/FlowSteps.jsx'
import { formatBytes } from '../../utils/format.js'
import RetrievalSettings from './RetrievalSettings.jsx'
import '../../styles/workspaces.css'

const CHARS_PER_TOKEN = 4 // rough rule of thumb for English text

export default function ConfigureDocument() {
  const { id } = useParams()
  const navigate = useNavigate()
  const { notify } = useOutletContext()
  const [workspace, setWorkspace] = useState(null)
  const [models, setModels] = useState(null)
  const [options, setOptions] = useState(null)
  const [form, setForm] = useState(null)
  const [preview, setPreview] = useState(null)
  const [previewError, setPreviewError] = useState('')
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    let active = true
    Promise.all([getWorkspace(id), getModels(), getWorkspaceOptions()]).then(([nextWorkspace, nextModels, nextOptions]) => {
      if (!active) return
      setWorkspace(nextWorkspace)
      setModels(nextModels)
      setOptions(nextOptions)
      const previous = { ...nextWorkspace.index, ...nextWorkspace.chat_settings }
      const defaults = nextOptions.defaults
      setForm({
        embedding_model: previous.embedding_model || pickDefault(nextModels.embeddings, 'nomic-embed-text'),
        llm_model: previous.llm_model || pickDefault(nextModels.llms, 'gemma3'),
        // documents indexed before stores were selectable have no vector_db: they are ChromaDB
        vector_db: previous.vector_db || (nextWorkspace.index ? 'chroma' : nextOptions.default_vector_db || 'chroma'),
        chunk_size: previous.chunk_size ?? defaults.chunk_size,
        chunk_overlap: previous.chunk_overlap ?? defaults.chunk_overlap,
        top_k: previous.top_k ?? defaults.top_k,
        temperature: previous.temperature ?? defaults.temperature,
        rerank: previous.rerank ?? defaults.rerank,
        rerank_top_n: previous.rerank_top_n ?? defaults.rerank_top_n,
        similarity_threshold: previous.similarity_threshold ?? defaults.similarity_threshold,
      })
    }).catch((loadError) => active && setError(loadError.message))
    return () => { active = false }
  }, [id])

  // Poll while the index is being built.
  const building = workspace?.status === 'building'
  useEffect(() => {
    if (!building) return undefined
    const timer = window.setInterval(async () => {
      try {
        const next = await getWorkspace(id)
        setWorkspace(next)
        if (next.status === 'ready') {
          notify(`Index ready: ${next.index.chunk_count} chunks in ${next.index.build_seconds}s.`)
        } else if (next.status === 'failed') {
          notify(next.error, 'error')
        }
      } catch (pollError) {
        setError(pollError.message)
      }
    }, 1000)
    return () => window.clearInterval(timer)
  }, [building, id, notify])

  // Live chunk preview, debounced.
  useEffect(() => {
    if (!form) return undefined
    const timer = window.setTimeout(async () => {
      try {
        setPreview(await previewChunks(id, { chunk_size: Number(form.chunk_size), chunk_overlap: Number(form.chunk_overlap) }))
        setPreviewError('')
      } catch (chunkError) {
        setPreviewError(chunkError.message)
      }
    }, 350)
    return () => window.clearTimeout(timer)
  }, [id, form?.chunk_size, form?.chunk_overlap]) // eslint-disable-line react-hooks/exhaustive-deps

  const set = (key) => (event) => {
    const value = event?.target ? (event.target.type === 'number' || event.target.type === 'range' ? Number(event.target.value) : event.target.value) : event
    setForm((current) => ({ ...current, [key]: value }))
  }

  const embedding = models?.embeddings.find((model) => model.name === form?.embedding_model)
  const contextChars = embedding?.context_tokens ? embedding.context_tokens * CHARS_PER_TOKEN : null
  const changesEmbedding = workspace?.index && form && workspace.index.embedding_model !== form.embedding_model
  const missingEmbeddings = useMemo(() => models?.catalog.embedding.filter((item) => !item.installed) || [], [models])
  const missingLlms = useMemo(() => models?.catalog.llm.filter((item) => !item.installed) || [], [models])
  const stores = options?.vector_dbs || []
  const store = stores.find((item) => item.key === form?.vector_db)
  const currentStore = workspace?.index ? (workspace.index.vector_db || 'chroma') : null
  const changesStore = currentStore && form && currentStore !== form.vector_db
  const storeMissing = form && stores.length > 0 && !store?.installed
  const overlapTooBig = form && form.chunk_overlap > form.chunk_size / 2
  const rerankTooMany = form && form.rerank && form.rerank_top_n > form.top_k
  const canBuild = form && form.embedding_model && form.llm_model && !storeMissing && !overlapTooBig && !rerankTooMany && !building && !submitting

  const submit = async (event) => {
    event.preventDefault()
    if (!canBuild) return
    setSubmitting(true)
    try {
      setWorkspace(await buildWorkspace(id, {
        ...form,
        temperature: Number(form.temperature),
        similarity_threshold: Number(form.similarity_threshold),
      }))
    } catch (buildError) {
      notify(buildError.message, 'error')
    } finally {
      setSubmitting(false)
    }
  }

  if (error) return <div className="api-feedback api-error" role="alert">{error} <Link to="/documents" className="text-link">Back to documents</Link></div>
  if (!workspace || !form) return <div className="api-feedback api-loading">Loading document…</div>

  const progress = workspace.progress
  const ready = workspace.status === 'ready'

  return <>
    <Link to="/documents" className="wf-back"><ArrowLeft size={14} /> All documents</Link>
    <PageHeading eyebrow="STEP 2 · CONFIGURE" title={workspace.file_name} description="Pick the models and chunking for this document. These settings are saved with its index." />
    <FlowSteps current={ready ? 3 : building ? 2 : 1} />

    <div className="wf-config-layout">
      <form className="wf-config-form" onSubmit={submit}>
        {!models.ollama_available && <div className="api-feedback api-error" role="alert">Ollama is not reachable: {models.error}. Start Ollama, then reload this page.</div>}

        <Card className="wf-panel">
          <h3><Cpu size={16} /> Models</h3>
          <div className="wf-field-grid">
            <Field label="Embedding model" hint="Turns chunks into vectors. Changing it later means rebuilding the index.">
              <SelectInput value={form.embedding_model} onChange={set('embedding_model')} disabled={building}>
                {!models.embeddings.length && <option value="">No embedding models installed</option>}
                {models.embeddings.map((model) => <option key={model.name} value={model.name}>{model.display_name} · {model.parameter_size}</option>)}
                {missingEmbeddings.length > 0 && <optgroup label="Not installed (see Models page)">
                  {missingEmbeddings.map((item) => <option key={item.name} disabled>{item.name}</option>)}
                </optgroup>}
              </SelectInput>
            </Field>
            <Field label="LLM" hint="Writes the answers. You can switch it in the chat without rebuilding.">
              <SelectInput value={form.llm_model} onChange={set('llm_model')} disabled={building}>
                {!models.llms.length && <option value="">No LLMs installed</option>}
                {models.llms.map((model) => <option key={model.name} value={model.name}>{model.display_name} · {model.parameter_size}</option>)}
                {missingLlms.length > 0 && <optgroup label="Not installed (see Models page)">
                  {missingLlms.map((item) => <option key={item.name} disabled>{item.name}</option>)}
                </optgroup>}
              </SelectInput>
            </Field>
          </div>
          {embedding?.notes && <p className="wf-note">{embedding.notes}</p>}
          {(!models.embeddings.length || !models.llms.length) && <p className="wf-note wf-warn"><AlertTriangle size={14} /> Download models first: <code>python scripts/setup_models.py</code> or use the <Link to="/models" className="text-link">Models page</Link>.</p>}
        </Card>

        <Card className="wf-panel">
          <h3><Database size={16} /> Vector database <Badge tone="slate">index-time</Badge></h3>
          <div className="wf-field-grid">
            <Field label="Store" hint="Where this document's vectors are kept, in its own folder (vector_db\<store>). Changing it later means rebuilding the index.">
              <SelectInput value={form.vector_db} onChange={set('vector_db')} disabled={building}>
                {stores.map((item) => <option key={item.key} value={item.key} disabled={!item.installed && item.key !== form.vector_db}>
                  {item.name}{item.key === options.default_vector_db ? ' (default)' : ''}{item.installed ? '' : ' · not installed'}
                </option>)}
              </SelectInput>
            </Field>
            <div className="wf-store-summary">
              {store && <p>{store.summary}</p>}
              <small>Package <code>{store?.package}</code> · <Link to="/vector-dbs" className="text-link">Vector DBs page</Link></small>
            </div>
          </div>
          {storeMissing && <p className="wf-note wf-warn"><AlertTriangle size={14} /> {store?.name || form.vector_db} is not installed. Install it on the <Link to="/vector-dbs" className="text-link">Vector DBs page</Link> or run <code>python scripts/setup_vectordbs.py {form.vector_db}</code>, then restart the backend.</p>}
          {changesStore && <p className="wf-note wf-warn"><AlertTriangle size={14} /> Changing the vector database needs a rebuild. The index is built again in {store?.name}; the current {workspace.index.vector_store || 'ChromaDB'} index keeps working until the new one is ready, and is then removed.</p>}
        </Card>

        <Card className="wf-panel">
          <h3><Scissors size={16} /> Chunking <Badge tone="slate">recursive character</Badge></h3>
          <div className="wf-field-grid">
            <Field label={`Chunk size: ${form.chunk_size} characters`} hint={`About ${Math.round(form.chunk_size / CHARS_PER_TOKEN)} tokens. Smaller chunks give precise matches; larger chunks keep more context per match.`}>
              <input className="wf-range" type="range" min={options.limits.chunk_size[0]} max={options.limits.chunk_size[1]} step="50" value={form.chunk_size} onChange={set('chunk_size')} disabled={building} />
            </Field>
            <Field label={`Chunk overlap: ${form.chunk_overlap} characters`} hint="Characters repeated from the end of one chunk at the start of the next, so a sentence cut at a boundary still appears whole in one chunk. 10–20% of chunk size is typical; max is half.">
              <input className="wf-range" type="range" min="0" max={Math.floor(form.chunk_size / 2)} step="10" value={Math.min(form.chunk_overlap, Math.floor(form.chunk_size / 2))} onChange={set('chunk_overlap')} disabled={building} />
            </Field>
          </div>
          {contextChars && form.chunk_size > contextChars && <p className="wf-note wf-warn"><AlertTriangle size={14} /> {embedding.display_name} reads about {embedding.context_tokens} tokens (~{contextChars} characters). Longer chunks are cut off when embedded.</p>}
          {previewError && <p className="wf-note wf-warn">{previewError}</p>}
          {preview && <div className="wf-chunk-preview">
            <div className="wf-chunk-stats">
              <span><strong>{preview.chunk_count}</strong> chunks</span>
              <span>avg <strong>{preview.avg_chars}</strong> chars</span>
              <span>min {preview.min_chars} · max {preview.max_chars}</span>
            </div>
            {preview.samples.map((sample) => <div key={sample.chunk_index} className="wf-chunk-sample">
              <small>Chunk {sample.chunk_index + 1} · {sample.location}</small>
              <p>{sample.text.slice(0, 260)}{sample.text.length > 260 ? '…' : ''}</p>
            </div>)}
          </div>}
        </Card>

        <Card className="wf-panel">
          <h3><Layers size={16} /> Retrieval and answers</h3>
          <RetrievalSettings value={form} onChange={(key, value) => setForm((current) => ({ ...current, [key]: value }))} limits={options.limits} rerankerModel={options.reranker_model} />
          <p className="wf-note">These can also be changed later from the chat page without rebuilding.</p>
        </Card>

        {changesEmbedding && <p className="wf-note wf-warn"><AlertTriangle size={14} /> The current index was built with {workspace.index.embedding_model}. Building now replaces it, and the chat will use {form.embedding_model}.</p>}

        <div className="wf-build-bar">
          {building ? <div className="wf-build-progress">
            <strong>{progress?.stage === 'embedding' ? `Embedding chunks ${progress.done} / ${progress.total}` : 'Preparing chunks…'}</strong>
            <ProgressBar value={progress?.total ? (progress.done / progress.total) * 100 : 5} color="blue" />
          </div> : <Button type="submit" size="lg" disabled={!canBuild}><Hammer size={16} /> {workspace.index ? 'Rebuild index' : 'Build index'}</Button>}
          {ready && !building && <Button type="button" variant="secondary" size="lg" onClick={() => navigate(`/documents/${id}/chat`)}><MessageSquareText size={16} /> Open chat</Button>}
          {workspace.error && (workspace.status === 'failed' || ready) && <span className="wf-error-text">{workspace.error}</span>}
        </div>
      </form>

      <aside className="wf-side">
        <Card className="wf-panel">
          <h3><Boxes size={16} /> Document</h3>
          <dl className="wf-kv">
            <div><dt>Format</dt><dd>{workspace.format}</dd></div>
            <div><dt>Size</dt><dd>{formatBytes(workspace.size_bytes)}</dd></div>
            <div><dt>{workspace.document.unit_label === 'pages' ? 'Pages' : 'Sections'}</dt><dd>{workspace.document.units}</dd></div>
            <div><dt>Words</dt><dd>{workspace.document.words.toLocaleString()}</dd></div>
            <div><dt>Characters</dt><dd>{workspace.document.characters.toLocaleString()}</dd></div>
          </dl>
          <div className="wf-preview-text"><small>Extracted text preview</small><p>{workspace.document.preview}</p></div>
        </Card>
        {workspace.index && <Card className="wf-panel">
          <h3>Current index</h3>
          <dl className="wf-kv">
            <div><dt>Vector DB</dt><dd>{workspace.index.vector_store || 'ChromaDB'}</dd></div>
            <div><dt>Embedding</dt><dd>{workspace.index.embedding_model}</dd></div>
            <div><dt>Dimensions</dt><dd>{workspace.index.embedding_dimension}</dd></div>
            <div><dt>Chunks</dt><dd>{workspace.index.chunk_count}</dd></div>
            <div><dt>Size / overlap</dt><dd>{workspace.index.chunk_size} / {workspace.index.chunk_overlap}</dd></div>
            <div><dt>Build time</dt><dd>{workspace.index.build_seconds}s</dd></div>
            <div><dt>Collection</dt><dd>{workspace.index.collection}</dd></div>
          </dl>
        </Card>}
      </aside>
    </div>
  </>
}

function pickDefault(models, preferred) {
  return (models.find((model) => model.name.startsWith(preferred)) || models[0])?.name || ''
}
