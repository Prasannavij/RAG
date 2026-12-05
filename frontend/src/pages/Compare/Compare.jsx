import { Fragment, useEffect, useState } from 'react'
import { Link, useOutletContext } from 'react-router-dom'
import { ArrowUp, Columns2, History } from 'lucide-react'
import { compareSetups, getCompareHistory, getEvaluation, getModels } from '../../workspacesApi.js'
import { Card, EmptyState, PageHeading, SectionTitle } from '../../components/ui.jsx'
import { DocumentSelect, SetupEditor, setupDiff, setupProblem, useReadyDocuments, useVectorDbs } from '../../components/SetupEditor.jsx'
import { cx } from '../../utils/format.js'
import '../../styles/workspaces.css'
import '../../styles/evaluation.css'

const ms = (value) => value == null ? '—' : value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`
const when = (iso) => iso ? new Date(iso).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : ''

function AnswerText({ text, onCite }) {
  return <>{text.split(/(\[\d{1,2}\])/g).map((part, index) => {
    const match = part.match(/^\[(\d{1,2})\]$/)
    return match
      ? <button key={index} type="button" className="wf-cite" onClick={() => onCite(Number(match[1]))}>{match[1]}</button>
      : <Fragment key={index}>{part}</Fragment>
  })}</>
}

// A first B that differs from A: another installed LLM if there is one.
function alternativeSetup(base, models) {
  const other = models?.llms?.find((m) => m.name !== base.llm_model && m.display_name !== base.llm_model)
  return other ? { ...base, llm_model: other.name } : { ...base, rerank: !base.rerank }
}

export default function Compare() {
  const { notify } = useOutletContext()
  const { documents, selected, select, error: listError } = useReadyDocuments()
  const [base, setBase] = useState(null)
  const [models, setModels] = useState(null)
  const stores = useVectorDbs()
  const [setupA, setSetupA] = useState(null)
  const [setupB, setSetupB] = useState(null)
  const [question, setQuestion] = useState('')
  const [pending, setPending] = useState(false)
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const id = selected?.id

  useEffect(() => { getModels().then(setModels).catch(() => {}) }, [])
  useEffect(() => {
    setBase(null); setResult(null); setHistory([])
    if (!id) return
    getEvaluation(id).then((data) => setBase(data.base)).catch((error) => notify(error.message, 'error'))
    getCompareHistory(id).then(setHistory).catch(() => {})
  }, [id]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!base) return
    setSetupA(base)
    setSetupB(alternativeSetup(base, models))
  }, [base, models])

  const problem = setupA && setupB && (setupProblem(setupA) || setupProblem(setupB))
  const ask = async (event) => {
    event?.preventDefault()
    if (!question.trim() || pending) return
    setPending(true)
    try {
      const next = await compareSetups(id, { question: question.trim(), setups: [setupDiff(setupA, base), setupDiff(setupB, base)] })
      setResult(next)
      setHistory((current) => [next, ...current])
    } catch (error) {
      notify(error.message, 'error')
    } finally {
      setPending(false)
    }
  }

  const heading = <PageHeading eyebrow="EXPERIMENT" title="Compare" description="Ask one question with two setups and read the answers and sources next to each other. Nothing here changes the document's own settings or chat."
    actions={documents?.length ? <DocumentSelect documents={documents} selected={selected} onSelect={select} /> : null} />

  if (listError) return <>{heading}<div className="api-feedback api-error">{listError}</div></>
  if (documents && !documents.length) return <>{heading}<Card><EmptyState icon={Columns2} title="No indexed documents yet" description="Upload a document and build its index first." action={<Link className="button button-primary button-md" to="/documents">Go to Documents</Link>} /></Card></>
  if (!documents || !setupA || !setupB) return <>{heading}<div className="api-loading">Loading…</div></>

  return <>
    {heading}
    <Card className="ev-card">
      <div className="ev-setups">
        <SetupEditor title="Setup A" tone="a" value={setupA} base={base} models={models} stores={stores} onChange={setSetupA} />
        <SetupEditor title="Setup B" tone="b" value={setupB} base={base} models={models} stores={stores} onChange={setSetupB} />
      </div>
      <form className="ev-ask" onSubmit={ask}>
        <input className="input" value={question} onChange={(e) => setQuestion(e.target.value)} placeholder={`Ask ${selected.file_name} a question…`} disabled={pending} />
        <button className="button button-primary button-md" type="submit" disabled={pending || !question.trim() || Boolean(problem)}>
          {pending ? <span className="button-spinner" /> : <ArrowUp size={16} />} {pending ? 'Asking both…' : 'Ask both'}
        </button>
      </form>
      {problem && <p className="wf-note wf-warn">{problem}</p>}
      {pending && <p className="wf-note">A answers first, then B. If a setup uses different index settings, its index is built first, which can take a minute the first time.</p>}
    </Card>

    {result && <CompareResult result={result} />}

    {history.length > 0 && <Card className="ev-card">
      <SectionTitle title={<><History size={16} /> Earlier comparisons</>} subtitle="Saved with the document (eval/compare_history.json). Click one to see it again." />
      <div className="table-scroll"><table className="data-table ev-table">
        <thead><tr><th>WHEN</th><th>QUESTION</th><th>A</th><th>B</th></tr></thead>
        <tbody>{history.map((entry) => <tr key={entry.id} className={cx('ev-history-row', result?.id === entry.id && 'ev-history-active')} onClick={() => setResult(entry)}>
          <td className="table-muted">{when(entry.created_at)}</td>
          <td>{entry.question}</td>
          {entry.results.map((side) => <td key={side.setup} className="table-muted">{side.label} · {ms(side.message.timings?.total_ms)}</td>)}
        </tr>)}</tbody>
      </table></div>
    </Card>}
  </>
}

function CompareResult({ result }) {
  const [selected, setSelected] = useState({})
  return <div className="ev-compare">
    {result.results.map((side) => {
      const message = side.message
      const settings = message.settings
      const chosen = selected[side.setup]
      return <Card key={side.setup} className={`ev-compare-col ev-setup-${side.setup.toLowerCase()}`}>
        <div className="ev-setup-title"><span className={`ev-letter ev-letter-${side.setup.toLowerCase()}`}>{side.setup}</span>{side.label}</div>
        <div className="ev-compare-meta">
          <span>{settings.llm_model} · {settings.embedding_model?.replace(':latest', '')}</span>
          <span>chunk {settings.chunk_size}/{settings.chunk_overlap} · top-k {settings.top_k}{settings.rerank ? ` · rerank → ${settings.rerank_top_n}` : ''}</span>
          <span>retrieval {ms(message.timings.retrieval_ms)} · answer {ms(message.timings.generation_ms)} · <strong>total {ms(message.timings.total_ms)}</strong></span>
        </div>
        <div className="ev-compare-answer"><AnswerText text={message.content} onCite={(n) => setSelected({ ...selected, [side.setup]: n })} /></div>
        {message.retrieval?.rerank_error && <p className="wf-note wf-warn">{message.retrieval.rerank_error}</p>}
        <div className="ev-compare-sources">
          <small className="wf-muted">{message.sources.length} source{message.sources.length === 1 ? '' : 's'} sent to the LLM (of {message.retrieval?.retrieved ?? '—'} retrieved)</small>
          {message.sources.map((source) => <div key={source.number} className={cx('ev-source', source.cited && 'ev-source-cited', chosen === source.number && 'ev-source-hit')} onClick={() => setSelected({ ...selected, [side.setup]: source.number })}>
            <span>[{source.number}] {source.location || 'Document'} · similarity {source.similarity?.toFixed(2)}{source.rerank_score != null ? ` · rerank ${Number(source.rerank_score).toFixed(2)}` : ''}{source.cited ? ' · cited' : ''}</span>
            <small>{chosen === source.number ? source.text : `${source.text.slice(0, 220)}${source.text.length > 220 ? '…' : ''}`}</small>
          </div>)}
        </div>
      </Card>
    })}
  </div>
}
