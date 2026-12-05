import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Activity, Clock3, Gauge, RefreshCw, SearchX } from 'lucide-react'
import { getMonitoring } from '../../workspacesApi.js'
import { Badge, Button, Card, EmptyState, PageHeading, SectionTitle, StatCard } from '../../components/ui.jsx'
import '../../styles/workspaces.css'
import '../../styles/evaluation.css'

const ms = (value) => value == null ? '—' : value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`
const pct = (value) => value == null ? '—' : `${Math.round(value * 100)}%`
const when = (iso) => iso ? new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—'

// Every question asked in Document chat or Compare is logged per document (query_log.jsonl).
// Evaluation runs are not logged here; their timings are in each run's results.
export default function Monitoring() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [documentId, setDocumentId] = useState('')
  const [kind, setKind] = useState('')
  const [storeFilter, setStoreFilter] = useState('')

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      setData(await getMonitoring())
      setError('')
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setLoading(false)
    }
  }, [])
  useEffect(() => { refresh() }, [refresh])

  const documents = useMemo(() => {
    const seen = new Map()
    data?.queries?.forEach((q) => seen.set(q.workspace_id, q.file_name))
    return [...seen.entries()]
  }, [data])
  const storeName = (key) => data?.by_store?.find((s) => s.store === (key || 'chroma'))?.name || key || 'ChromaDB'
  const queries = (data?.queries || []).filter((q) => (!documentId || q.workspace_id === documentId) && (!kind || q.kind === kind)
    && (!storeFilter || (q.vector_db || 'chroma') === storeFilter))
  const summary = data?.summary

  return <>
    <PageHeading eyebrow="PERFORMANCE" title="Monitoring" description="Latency and retrieval for every question asked in Document chat and Compare, newest first. Kept even when a chat is cleared."
      actions={<Button variant="secondary" onClick={refresh} disabled={loading}>{loading ? <span className="button-spinner" /> : <RefreshCw size={14} />} Refresh</Button>} />
    {error && <div className="api-feedback api-error" role="alert">{error}</div>}

    <div className="stats-grid">
      <StatCard icon={Activity} label="Questions logged" value={summary ? summary.queries : '—'} hint={summary ? `Across ${summary.documents} document${summary.documents === 1 ? '' : 's'}` : ''} accent="violet" />
      <StatCard icon={Clock3} label="Median time to answer" value={ms(summary?.p50_total_ms)} hint={`Slowest 5%: over ${ms(summary?.p95_total_ms)}`} accent="blue" />
      <StatCard icon={Gauge} label="Average retrieval" value={ms(summary?.avg_retrieval_ms)} hint={`First token after ${ms(summary?.avg_first_token_ms)} on average`} accent="mint" />
      <StatCard icon={SearchX} label="“Not found” answers" value={pct(summary?.not_found_rate)} hint="No chunk passed the similarity threshold" accent="orange" />
    </div>

    {data && !data.queries.length ? <Card><EmptyState icon={Activity} title="No questions yet" description="Ask something in a document's chat or on the Compare page and it shows up here." action={<Link className="button button-primary button-md" to="/documents">Go to Documents</Link>} /></Card> : <>
      {data?.by_model?.length > 0 && <Card className="ev-card">
        <SectionTitle title="By model" subtitle="Average time per answer, retrieval plus generation" />
        <div className="ev-model-bars">{data.by_model.map((model) => {
          const max = Math.max(...data.by_model.map((m) => m.avg_total_ms || 0)) || 1
          return <div key={model.model} className="ev-model-bar">
            <span>{model.model.replace(':latest', '')}</span>
            <div><i style={{ width: `${((model.avg_total_ms || 0) / max) * 100}%` }} /></div>
            <strong>{ms(model.avg_total_ms)}</strong>
            <small>{model.queries} question{model.queries === 1 ? '' : 's'}</small>
          </div>
        })}</div>
      </Card>}

      {data?.by_store?.length > 0 && <Card className="ev-card">
        <SectionTitle title="By vector database" subtitle="Vector search alone, and retrieval including the query embedding" />
        <div className="ev-model-bars">{data.by_store.map((item) => {
          const max = Math.max(...data.by_store.map((s) => s.avg_retrieval_ms || 0)) || 1
          return <div key={item.store} className="ev-model-bar">
            <span>{item.name}</span>
            <div><i style={{ width: `${((item.avg_retrieval_ms || 0) / max) * 100}%` }} /></div>
            <strong>{ms(item.avg_retrieval_ms)}</strong>
            <small>search {item.avg_search_ms == null ? '—' : `${item.avg_search_ms.toFixed(1)} ms`} · {item.queries} question{item.queries === 1 ? '' : 's'}</small>
          </div>
        })}</div>
      </Card>}

      <Card className="ev-card">
        <SectionTitle title="Recent questions" subtitle={`${queries.length} shown`} action={<div className="ev-toolbar">
          <select className="input select-input" value={documentId} onChange={(e) => setDocumentId(e.target.value)}>
            <option value="">All documents</option>
            {documents.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
          </select>
          <select className="input select-input" value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="">Chat and Compare</option><option value="chat">Chat only</option><option value="compare">Compare only</option>
          </select>
          {data?.by_store?.length > 1 && <select className="input select-input" value={storeFilter} onChange={(e) => setStoreFilter(e.target.value)}>
            <option value="">All vector DBs</option>
            {data.by_store.map((s) => <option key={s.store} value={s.store}>{s.name}</option>)}
          </select>}
        </div>} />
        <div className="table-scroll"><table className="data-table ev-table">
          <thead><tr><th>WHEN</th><th>DOCUMENT</th><th>QUESTION</th><th>MODELS</th><th>VECTOR DB</th><th>RETRIEVAL</th><th>FIRST TOKEN</th><th>TOTAL</th><th>CHUNKS</th><th>BEST MATCH</th></tr></thead>
          <tbody>{queries.map((q, index) => <tr key={`${q.workspace_id}-${q.created_at}-${index}`}>
            <td className="table-muted">{when(q.created_at)}</td>
            <td className="table-muted"><Link className="text-link" to={`/documents/${q.workspace_id}/chat`}>{q.file_name}</Link></td>
            <td>{q.question || <span className="wf-muted">(not recorded)</span>} {q.kind === 'compare' && <Badge tone="violet">{q.label?.split(':')[0] || 'Compare'}</Badge>} {q.not_found && <Badge tone="orange">not found</Badge>}</td>
            <td className="table-muted">{q.llm_model}{q.embedding_model && <small className="ev-quote">{q.embedding_model.replace(':latest', '')}</small>}</td>
            <td className="table-muted">{storeName(q.vector_db)}</td>
            <td className="table-muted" title={q.search_ms != null ? `Vector search ${q.search_ms} ms` : undefined}>{ms(q.timings?.retrieval_ms)}</td>
            <td className="table-muted">{ms(q.timings?.first_token_ms)}</td>
            <td><strong>{ms(q.timings?.total_ms)}</strong></td>
            <td className="table-muted" title="Sent to the LLM / passed the threshold / retrieved">{q.kept ?? '—'} / {q.above_threshold ?? '—'} / {q.retrieved ?? '—'}{q.reranked ? ' · reranked' : ''}</td>
            <td className="table-muted">{q.top_similarity == null ? '—' : q.top_similarity.toFixed(2)}</td>
          </tr>)}</tbody>
        </table></div>
      </Card>
    </>}
  </>
}
