import { Fragment, useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useOutletContext } from 'react-router-dom'
import { CheckCircle2, ChevronDown, ChevronRight, FlaskConical, History, Play, Plus, Sparkles, Trash2, XCircle } from 'lucide-react'
import {
  addQuestion, clearQuestions, deleteEvaluationRun, deleteQuestion, generateQuestions, getEvaluation, getEvaluationRun,
  getModels, startEvaluation,
} from '../../workspacesApi.js'
import { Badge, Button, Card, EmptyState, PageHeading, ProgressBar, SectionTitle } from '../../components/ui.jsx'
import { DocumentSelect, SetupEditor, setupDiff, setupProblem, useReadyDocuments, useVectorDbs } from '../../components/SetupEditor.jsx'
import { cx } from '../../utils/format.js'
import '../../styles/workspaces.css'
import '../../styles/evaluation.css'

const pct = (value) => value == null ? '—' : `${Math.round(value * 100)}%`
const score = (value) => value == null ? '—' : value.toFixed(1)
const ms = (value) => value == null ? '—' : value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`
const when = (iso) => iso ? new Date(iso).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : ''

// Higher is better unless lower is set. Used to mark the better setup.
const METRICS = [
  { key: 'hit_rate', label: 'Retrieval hit rate', format: pct, hint: 'Share of questions where a chunk containing the answer reached the LLM.' },
  { key: 'mrr', label: 'MRR', format: (v) => v == null ? '—' : v.toFixed(2), hint: 'Mean reciprocal rank: 1.0 means the answer chunk was always the first source.' },
  { key: 'correctness', label: 'Correctness (judge, 1–5)', format: score, hint: 'LLM judge: does the answer state the same facts as the expected answer?' },
  { key: 'relevance', label: 'Relevance (judge, 1–5)', format: score, hint: 'LLM judge: does the answer address the question?' },
  { key: 'answer_f1', label: 'Answer word overlap (F1)', format: pct, hint: 'Word overlap between the answer and the expected answer. Rough, but needs no judge.' },
  { key: 'not_found_rate', label: '“Not found” answers', format: pct, lower: true, hint: 'Questions where no chunk passed the similarity threshold.' },
  { key: 'avg_total_ms', label: 'Average time per answer', format: ms, lower: true, hint: 'Retrieval plus generation, without the judge.' },
]

// A sensible first B: half the chunk size for big chunks, double for small ones.
function alternativeSetup(base) {
  const size = base.chunk_size >= 600 ? Math.round(base.chunk_size / 2 / 50) * 50 : Math.min(base.chunk_size * 2, 4000)
  return { ...base, chunk_size: size, chunk_overlap: Math.min(base.chunk_overlap, Math.floor(size / 4)) }
}

function better(metric, a, b) {
  if (a == null || b == null || a === b) return null
  return (metric.lower ? a < b : a > b) ? 'A' : 'B'
}

export default function Evaluation() {
  const { notify } = useOutletContext()
  const { documents, selected, select, error: listError } = useReadyDocuments()
  const [data, setData] = useState(null)
  const [models, setModels] = useState(null)
  const stores = useVectorDbs()
  const [error, setError] = useState('')
  const [count, setCount] = useState(10)
  const [genModel, setGenModel] = useState('')
  const [setupA, setSetupA] = useState(null)
  const [setupB, setSetupB] = useState(null)
  const [useB, setUseB] = useState(true)
  const [judge, setJudge] = useState(true)
  const [judgeModel, setJudgeModel] = useState('')
  const [runId, setRunId] = useState(null)
  const [run, setRun] = useState(null)
  const [adding, setAdding] = useState(false)
  const [manual, setManual] = useState({ question: '', expected_answer: '' })
  const [showQuestions, setShowQuestions] = useState(false)
  const [busy, setBusy] = useState(false)
  const id = selected?.id

  const load = useCallback(async () => {
    if (!id) return
    try {
      const next = await getEvaluation(id)
      setData(next)
      setError('')
      return next
    } catch (loadError) {
      setError(loadError.message)
    }
  }, [id])

  // New document: reset the setups to its current settings and show its latest run.
  useEffect(() => {
    setData(null); setRun(null); setRunId(null); setSetupA(null); setSetupB(null)
    if (!id) return
    load().then((next) => {
      if (!next?.base) return
      setSetupA(next.base)
      setSetupB(alternativeSetup(next.base))
      setGenModel(next.base.llm_model)
      setJudgeModel(next.base.llm_model)
      setRunId(next.runs[0]?.id || null)
    })
  }, [id, load])

  useEffect(() => { getModels().then(setModels).catch(() => {}) }, [])

  // Poll while questions are generated or a run is in progress.
  const active = data?.generating || data?.running || data?.testset?.generation?.status === 'running'
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(load, 1500)
    return () => window.clearInterval(timer)
  }, [active, load])

  useEffect(() => {
    if (!id || !runId) { setRun(null); return }
    let alive = true
    getEvaluationRun(id, runId).then((next) => alive && setRun(next)).catch(() => alive && setRun(null))
    return () => { alive = false }
  }, [id, runId, data?.runs?.find((r) => r.id === runId)?.progress?.done, data?.runs?.find((r) => r.id === runId)?.status])

  const act = async (call, message) => {
    setBusy(true)
    try {
      const result = await call()
      if (message) notify(message)
      await load()
      return result
    } catch (actionError) {
      notify(actionError.message, 'error')
    } finally {
      setBusy(false)
    }
  }

  const generate = (append) => act(() => generateQuestions(id, { count, llm_model: genModel || undefined, append }), 'Writing test questions…')
  const startRun = async () => {
    const setups = [setupDiff(setupA, data.base), ...(useB ? [setupDiff(setupB, data.base)] : [])]
    const started = await act(() => startEvaluation(id, { setups, judge_model: judge ? judgeModel || undefined : undefined }), 'Evaluation started.')
    if (started?.id) setRunId(started.id)
  }
  const saveManual = async () => {
    const ok = await act(() => addQuestion(id, manual), 'Question added.')
    if (ok) { setManual({ question: '', expected_answer: '' }); setAdding(false) }
  }

  const questions = data?.testset?.questions || []
  const generation = data?.testset?.generation
  const problem = setupA && (setupProblem(setupA) || (useB && setupB && setupProblem(setupB)))

  if (listError) return <><Heading /><div className="api-feedback api-error">{listError}</div></>
  if (documents && !documents.length) return <><Heading /><Card><EmptyState icon={FlaskConical} title="No indexed documents yet" description="Upload a document and build its index first. Then come back to test how well it answers." action={<Link className="button button-primary button-md" to="/documents">Go to Documents</Link>} /></Card></>
  if (!documents || !selected) return <><Heading /><div className="api-loading">Loading…</div></>

  return <>
    <Heading actions={<DocumentSelect documents={documents} selected={selected} onSelect={select} />} />
    {error && <div className="api-feedback api-error" role="alert">{error}</div>}

    {/* 1. Test questions */}
    <Card className="ev-card">
      <SectionTitle title={<><span className="ev-step">1</span> Test questions</>} subtitle="The LLM reads evenly spaced passages of the document and writes one question per passage, with the expected answer and the exact sentence it comes from." action={questions.length > 0 && <Badge tone="violet">{questions.length} questions</Badge>} />
      <div className="ev-toolbar">
        <label className="ev-inline"><span>How many</span>
          <select className="input select-input" value={count} onChange={(e) => setCount(Number(e.target.value))}>{[5, 10, 15, 20, 30].map((n) => <option key={n}>{n}</option>)}</select>
        </label>
        <label className="ev-inline"><span>Written by</span>
          <select className="input select-input" value={genModel} onChange={(e) => setGenModel(e.target.value)}>
            {models?.llms?.map((m) => <option key={m.name} value={m.name}>{m.display_name}</option>) || <option>{genModel}</option>}
          </select>
        </label>
        <Button onClick={() => generate(false)} disabled={busy || active}><Sparkles size={15} /> {questions.length ? 'Replace with new questions' : 'Generate questions'}</Button>
        {questions.length > 0 && <Button variant="secondary" onClick={() => generate(true)} disabled={busy || active}><Plus size={15} /> Add more</Button>}
        <Button variant="secondary" onClick={() => setAdding(!adding)} disabled={busy}><Plus size={15} /> Write one</Button>
        {questions.length > 0 && <Button variant="secondary" className="wf-delete" onClick={() => act(() => clearQuestions(id), 'Questions removed.')} disabled={busy || active}><Trash2 size={14} /> Clear</Button>}
      </div>
      {generation?.status === 'running' && <div className="ev-progress"><span>Writing question {Math.min(generation.done + 1, generation.total)} of {generation.total} with {generation.model}…</span><ProgressBar value={generation.total ? (generation.done / generation.total) * 100 : 5} /></div>}
      {generation?.status === 'failed' && <p className="wf-error-text">{generation.error}</p>}
      {generation?.status === 'done' && (generation.skipped > 0 || generation.note) && <p className="wf-note wf-warn">{generation.note} {generation.skipped > 0 && `${generation.skipped} passage(s) were skipped because the model did not return a usable question.`}</p>}
      {adding && <div className="ev-manual">
        <input className="input" placeholder="Question" value={manual.question} onChange={(e) => setManual({ ...manual, question: e.target.value })} />
        <input className="input" placeholder="Expected answer" value={manual.expected_answer} onChange={(e) => setManual({ ...manual, expected_answer: e.target.value })} />
        <Button onClick={saveManual} disabled={busy || manual.question.trim().length < 3 || !manual.expected_answer.trim()}>Add</Button>
      </div>}
      {questions.length > 0 && <>
        <button type="button" className="text-link ev-toggle" onClick={() => setShowQuestions(!showQuestions)}>{showQuestions ? <ChevronDown size={14} /> : <ChevronRight size={14} />} {showQuestions ? 'Hide' : 'Show'} questions</button>
        {showQuestions && <div className="table-scroll"><table className="data-table ev-table">
          <thead><tr><th>QUESTION</th><th>EXPECTED ANSWER</th><th>FROM</th><th /></tr></thead>
          <tbody>{questions.map((q) => <tr key={q.id}>
            <td>{q.question}</td>
            <td className="table-muted">{q.expected_answer}{q.quote && <small className="ev-quote">“{q.quote}”</small>}</td>
            <td className="table-muted">{q.source === 'manual' ? 'Written by you' : q.location || 'Document'}</td>
            <td><button type="button" className="icon-button" aria-label="Delete question" onClick={() => act(() => deleteQuestion(id, q.id))} disabled={busy}><Trash2 size={14} /></button></td>
          </tr>)}</tbody>
        </table></div>}
      </>}
    </Card>

    {/* 2. Settings to test */}
    {setupA && <Card className="ev-card">
      <SectionTitle title={<><span className="ev-step">2</span> Settings to test</>} subtitle="A starts as the document's current settings. Turn on B to compare a change, for example a smaller chunk size, another embedding model, a higher top-k or reranking off." />
      <div className={cx('ev-setups', !useB && 'ev-setups-single')}>
        <SetupEditor title="Setup A" tone="a" value={setupA} base={data.base} models={models} stores={stores} onChange={setSetupA} />
        {useB
          ? <SetupEditor title="Setup B" tone="b" value={setupB} base={data.base} models={models} stores={stores} onChange={setSetupB} />
          : <button type="button" className="ev-add-b" onClick={() => setUseB(true)}><Plus size={18} /> Compare with a second setup</button>}
      </div>
      <div className="ev-toolbar ev-run-bar">
        {useB && <Button variant="secondary" onClick={() => setUseB(false)}>Only test A</Button>}
        <label className="ev-check"><input type="checkbox" checked={judge} onChange={(e) => setJudge(e.target.checked)} /> Score answers with an LLM judge</label>
        {judge && <select className="input select-input ev-judge" value={judgeModel} onChange={(e) => setJudgeModel(e.target.value)}>
          {models?.llms?.map((m) => <option key={m.name} value={m.name}>{m.display_name}</option>) || <option>{judgeModel}</option>}
        </select>}
        <span className="ev-spacer" />
        <span className="wf-muted">{questions.length} questions × {useB ? 2 : 1} setup{useB ? 's' : ''}{judge ? ' + judge' : ''}</span>
        <Button onClick={startRun} disabled={busy || active || !questions.length || Boolean(problem)}><Play size={15} /> Run evaluation</Button>
      </div>
      {!questions.length && <p className="wf-note">Generate or write test questions first.</p>}
    </Card>}

    {/* 3. Results */}
    {run && <RunResults run={run} />}

    {/* History */}
    {data?.runs?.length > 0 && <Card className="ev-card">
      <SectionTitle title={<><History size={16} /> History</>} subtitle="Every run is saved with its settings and scores (documents/uploads/<id>/eval/)." />
      <div className="table-scroll"><table className="data-table ev-table">
        <thead><tr><th>WHEN</th><th>SETUPS</th><th>QUESTIONS</th><th>HIT RATE</th><th>CORRECTNESS</th><th>STATUS</th><th /></tr></thead>
        <tbody>{data.runs.map((r) => <tr key={r.id} className={cx('ev-history-row', r.id === runId && 'ev-history-active')} onClick={() => setRunId(r.id)}>
          <td>{when(r.created_at)}</td>
          <td>{r.setups.map((s) => <div key={s.setup}><span className={`ev-letter ev-letter-${s.setup.toLowerCase()}`}>{s.setup}</span> {s.label}</div>)}</td>
          <td className="table-muted">{r.question_count}</td>
          <td>{r.setups.map((s) => <div key={s.setup}>{pct(s.summary?.hit_rate)}</div>)}</td>
          <td>{r.setups.map((s) => <div key={s.setup}>{score(s.summary?.correctness)}</div>)}</td>
          <td><Badge tone={r.status === 'done' ? 'green' : r.status === 'running' ? 'blue' : 'red'}>{r.status === 'running' ? `${r.progress?.done}/${r.progress?.total}` : r.status}</Badge></td>
          <td><button type="button" className="icon-button" aria-label="Delete run" disabled={r.status === 'running' || busy} onClick={(e) => { e.stopPropagation(); act(() => deleteEvaluationRun(id, r.id)).then(() => r.id === runId && setRunId(null)) }}><Trash2 size={14} /></button></td>
        </tr>)}</tbody>
      </table></div>
    </Card>}
  </>
}

function Heading({ actions }) {
  return <PageHeading eyebrow="QUALITY" title="Evaluation" description="Test how well a document answers: generate questions from it, run them, and score retrieval and answers. Compare two settings side by side." actions={actions} />
}

function RunResults({ run }) {
  const [open, setOpen] = useState(null)
  const [a, b] = run.setups
  const running = run.status === 'running'
  const rows = useMemo(() => a.rows.map((row, index) => ({ a: row, b: b?.rows?.[index] })), [a, b])

  return <Card className="ev-card">
    <SectionTitle title={<><span className="ev-step">3</span> Results</>} subtitle={`${when(run.created_at)} · ${run.question_count} questions${run.judge_model ? ` · judged by ${run.judge_model}` : ' · no judge'}`} action={<Badge tone={run.status === 'done' ? 'green' : running ? 'blue' : 'red'}>{running ? 'Running' : run.status}</Badge>} />
    {running && <div className="ev-progress"><span>{run.progress?.stage}{run.progress?.index_total ? ` (${run.progress.index_done}/${run.progress.index_total} chunks)` : ''} · {run.progress?.done} of {run.progress?.total} answers</span><ProgressBar value={run.progress?.total ? (run.progress.done / run.progress.total) * 100 : 3} /></div>}
    {run.error && <p className="wf-error-text">{run.error}</p>}

    <div className="table-scroll"><table className="data-table ev-metrics">
      <thead><tr><th>METRIC</th>{run.setups.map((s) => <th key={s.setup}><span className={`ev-letter ev-letter-${s.setup.toLowerCase()}`}>{s.setup}</span> {s.label}</th>)}</tr></thead>
      <tbody>{METRICS.map((metric) => {
        const winner = b ? better(metric, a.summary?.[metric.key], b.summary?.[metric.key]) : null
        return <tr key={metric.key}>
          <td><strong>{metric.label}</strong><small>{metric.hint}</small></td>
          {run.setups.map((s) => <td key={s.setup} className={cx('ev-metric-value', winner === s.setup && 'ev-winner')}>{metric.format(s.summary?.[metric.key])}</td>)}
        </tr>
      })}</tbody>
    </table></div>

    <h3 className="ev-subhead">Per question</h3>
    <div className="table-scroll"><table className="data-table ev-table ev-questions">
      <thead><tr><th /><th>QUESTION</th>{run.setups.map((s) => <th key={s.setup}><span className={`ev-letter ev-letter-${s.setup.toLowerCase()}`}>{s.setup}</span> FOUND · SCORE</th>)}</tr></thead>
      <tbody>{rows.map(({ a: rowA, b: rowB }, index) => <Fragment key={rowA.question_id + index}>
        <tr className="ev-history-row" onClick={() => setOpen(open === index ? null : index)}>
          <td>{open === index ? <ChevronDown size={14} /> : <ChevronRight size={14} />}</td>
          <td>{rowA.question}</td>
          {[rowA, rowB].filter(Boolean).map((row, i) => <td key={i}><RowScore row={row} /></td>)}
        </tr>
        {open === index && <tr className="ev-detail"><td /><td colSpan={1 + run.setups.length}>
          <div className="ev-expected"><strong>Expected:</strong> {rowA.expected_answer}</div>
          <div className={cx('ev-answers', !rowB && 'ev-answers-single')}>
            {[rowA, rowB].filter(Boolean).map((row, i) => <div key={i} className="ev-answer">
              <div className="ev-answer-head"><span className={`ev-letter ev-letter-${i ? 'b' : 'a'}`}>{i ? 'B' : 'A'}</span> {row.timings && ms(row.timings.total_ms)}{row.judge?.reason && <em> · {row.judge.reason}</em>}</div>
              {row.error ? <p className="wf-error-text">{row.error}</p> : <p>{row.answer}</p>}
              {row.sources?.map((source) => <div key={source.number} className={cx('ev-source', row.rank === source.number && 'ev-source-hit')}>
                <span>[{source.number}] {source.location || 'Document'} · {source.similarity?.toFixed(2)}{row.rank === source.number && ' · contains the answer'}</span>
                <small>{source.text?.slice(0, 240)}{source.text?.length > 240 ? '…' : ''}</small>
              </div>)}
            </div>)}
          </div>
        </td></tr>}
      </Fragment>)}</tbody>
    </table></div>
    {!rows.length && running && <p className="wf-note">Results appear here as each answer finishes.</p>}
  </Card>
}

function RowScore({ row }) {
  if (row.error) return <Badge tone="red">Error</Badge>
  return <span className="ev-row-score">
    {row.hit ? <CheckCircle2 size={14} className="ev-ok" /> : <XCircle size={14} className="ev-miss" />}
    <span>{row.hit ? `#${row.rank}` : row.not_found ? 'not found' : 'missed'}</span>
    {row.judge?.correctness != null && <Badge tone={row.judge.correctness >= 4 ? 'green' : row.judge.correctness >= 3 ? 'yellow' : 'red'}>{row.judge.correctness}/5</Badge>}
  </span>
}
