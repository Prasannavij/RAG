import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useOutletContext, useParams } from 'react-router-dom'
import { ArrowLeft, ArrowUp, BookOpen, Clock3, Columns2, Copy, FlaskConical, Settings2, Sparkles, Square, Trash2 } from 'lucide-react'
import {
  clearMessages, getMessages, getModels, getWorkspace, getWorkspaceOptions, streamChat, updateChatSettings,
} from '../../workspacesApi.js'
import { Badge, Button, Field, SelectInput } from '../../components/ui.jsx'
import FlowSteps from '../../components/FlowSteps.jsx'
import { cx } from '../../utils/format.js'
import RetrievalSettings from './RetrievalSettings.jsx'
import '../../styles/workspaces.css'

const STARTERS = ['Summarize this document in five bullet points.', 'What are the key terms or definitions?', 'What questions does this document answer?']

// Turns "text [1][2]" into text with clickable citation chips.
function AnswerText({ text, onCite }) {
  const parts = text.split(/(\[\d{1,2}\])/g)
  return <>{parts.map((part, index) => {
    const match = part.match(/^\[(\d{1,2})\]$/)
    return match
      ? <button key={index} type="button" className="wf-cite" onClick={() => onCite(Number(match[1]))}>{match[1]}</button>
      : <Fragment key={index}>{part}</Fragment>
  })}</>
}

export default function DocumentChat() {
  const { id } = useParams()
  const { notify } = useOutletContext()
  const navigate = useNavigate()
  const [workspace, setWorkspace] = useState(null)
  const [models, setModels] = useState(null)
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState(null) // { messageId, number }
  const [showSettings, setShowSettings] = useState(false)
  const [backendStale, setBackendStale] = useState(false)
  const scrollRef = useRef(null)
  const layoutRef = useRef(null)
  const [layoutHeight, setLayoutHeight] = useState(null)
  const abortRef = useRef(null)

  useEffect(() => {
    let active = true
    getWorkspaceOptions().then((options) => active && setBackendStale(!options.api_version)).catch(() => {})
    Promise.all([getWorkspace(id), getMessages(id), getModels()]).then(([nextWorkspace, history, nextModels]) => {
      if (!active) return
      setWorkspace(nextWorkspace)
      setMessages(history)
      setModels(nextModels)
    }).catch((loadError) => active && setError(loadError.message))
    return () => { active = false; abortRef.current?.abort() }
  }, [id])

  // Size the chat so the input box always ends inside the window, whatever is above it.
  useEffect(() => {
    const fit = () => {
      const element = layoutRef.current
      if (!element || window.innerWidth <= 1020) { setLayoutHeight(null); return }
      const top = element.getBoundingClientRect().top + window.scrollY
      setLayoutHeight(Math.max(420, window.innerHeight - top - 24))
    }
    fit()
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [workspace?.status, workspace?.chat_settings?.similarity_threshold, showSettings])

  // Stay pinned to the newest message unless the user has scrolled up to read.
  const [pinned, setPinned] = useState(true)
  const [openSources, setOpenSources] = useState({})
  const onScroll = (event) => {
    const element = event.currentTarget
    setPinned(element.scrollHeight - element.scrollTop - element.clientHeight < 80)
  }
  // Instant jumps only: a smooth scroll fires scroll events part-way and would un-pin the view.
  const scrollToLatest = () => {
    const element = scrollRef.current
    if (element) element.scrollTop = element.scrollHeight
  }
  useEffect(() => {
    if (pinned) scrollToLatest()
  }, [messages, layoutHeight]) // eslint-disable-line react-hooks/exhaustive-deps

  const lastAssistant = useMemo(() => [...messages].reverse().find((message) => message.role === 'assistant'), [messages])
  const activeMessage = messages.find((message) => message.id === selected?.messageId) || lastAssistant
  const activeSources = activeMessage?.sources || []

  const send = async (text = question) => {
    const trimmed = text.trim()
    if (!trimmed || pending) return
    const pendingId = `pending-${Date.now()}`
    setQuestion('')
    setError('')
    setPending(true)
    setPinned(true)
    setMessages((current) => [...current,
      { id: `user-${Date.now()}`, role: 'user', content: trimmed },
      { id: pendingId, role: 'assistant', content: '', sources: [], streaming: true },
    ])
    setSelected({ messageId: pendingId, number: null })
    const update = (patch) => setMessages((current) => current.map((message) => message.id === pendingId ? { ...message, ...patch(message) } : message))
    abortRef.current = new AbortController()
    try {
      await streamChat(id, { question: trimmed }, (event) => {
        if (event.type === 'sources') update(() => ({ sources: event.sources, settings: event.settings, retrieval: event.retrieval }))
        else if (event.type === 'token') update((message) => ({ content: message.content + event.content }))
        else if (event.type === 'done') {
          update(() => ({ ...event.message, streaming: false }))
          setSelected((current) => current?.messageId === pendingId ? { messageId: event.message.id, number: null } : current)
        } else if (event.type === 'error') throw new Error(event.detail)
      }, abortRef.current.signal)
    } catch (sendError) {
      if (sendError.name === 'AbortError') {
        update(() => ({ streaming: false, stopped: true }))
      } else {
        setError(sendError.message)
        setMessages((current) => current.filter((message) => message.id !== pendingId))
        notify(sendError.message, 'error')
      }
    } finally {
      setPending(false)
      abortRef.current = null
    }
  }

  // Apply changes on screen at once, then save them together after a short pause
  // (a slider drag would otherwise send one request per step, and replies could arrive out of order).
  const pendingPatch = useRef({})
  const saveTimer = useRef(null)
  const saveSettings = (patch) => {
    setWorkspace((current) => ({ ...current, chat_settings: { ...current.chat_settings, ...patch } }))
    pendingPatch.current = { ...pendingPatch.current, ...patch }
    window.clearTimeout(saveTimer.current)
    saveTimer.current = window.setTimeout(async () => {
      const sent = pendingPatch.current
      pendingPatch.current = {}
      try {
        const saved = await updateChatSettings(id, sent)
        const ignored = Object.keys(sent).filter((key) => saved.chat_settings?.[key] !== sent[key])
        if (ignored.length) {
          setBackendStale(true)
          notify(`The backend did not save ${ignored.join(', ')}. Restart the backend so it runs the latest code.`, 'error')
        }
        if (!Object.keys(pendingPatch.current).length) setWorkspace(saved)
      } catch (saveError) {
        notify(saveError.message, 'error')
        getWorkspace(id).then(setWorkspace).catch(() => {})
      }
    }, 400)
  }
  useEffect(() => () => window.clearTimeout(saveTimer.current), [])

  // Keep "keep after reranking" within top-k so the backend never rejects the change.
  const changeRetrieval = (key, value) => {
    const next = { ...workspace.chat_settings, [key]: value }
    const patch = { [key]: value }
    if (next.rerank && (next.rerank_top_n ?? 4) > next.top_k) patch.rerank_top_n = next.top_k
    saveSettings(patch)
  }

  const clear = async () => {
    if (!window.confirm('Clear the chat history for this document?')) return
    try {
      await clearMessages(id)
      setMessages([])
      setSelected(null)
    } catch (clearError) {
      notify(clearError.message, 'error')
    }
  }

  if (error && !workspace) return <div className="api-feedback api-error" role="alert">{error}</div>
  if (!workspace) return <div className="api-feedback api-loading">Loading chat…</div>
  if (workspace.status !== 'ready') {
    return <div className="api-feedback" role="status">This document is not indexed yet. <Link className="text-link" to={`/documents/${id}/configure`}>Set it up</Link></div>
  }

  const { index, chat_settings: settings } = workspace

  return <>
    <Link to="/documents" className="wf-back"><ArrowLeft size={14} /> All documents</Link>
    <div className="wf-chat-heading">
      <div>
        <div className="eyebrow">STEP 4 · CHAT</div>
        <h1>{workspace.file_name}</h1>
        <div className="wf-chips">
          <Badge tone="violet">LLM {settings.llm_model}</Badge>
          <Badge tone="blue">Embedding {index.embedding_model.replace(":latest", "")}</Badge>
          <Badge tone="slate">{index.chunk_count} chunks · {index.chunk_size}/{index.chunk_overlap}</Badge>
          <Badge tone="slate">top-k {settings.top_k}{settings.rerank ? ` · rerank → ${settings.rerank_top_n ?? settings.top_k}` : ' · no rerank'}</Badge>
          <Badge tone="slate">min similarity {Number(settings.similarity_threshold ?? 0).toFixed(2)}</Badge>
        </div>
      </div>
      <div className="wf-chat-actions">
        <Button variant="secondary" onClick={() => navigate(`/evaluation?doc=${id}`)} title="Test this document's answers with generated questions"><FlaskConical size={15} /> Evaluate</Button>
        <Button variant="secondary" onClick={() => navigate(`/compare?doc=${id}`)} title="Ask one question with two setups side by side"><Columns2 size={15} /> Compare</Button>
        <Button variant="secondary" onClick={() => setShowSettings(!showSettings)}><Settings2 size={15} /> Answer settings</Button>
        <Button variant="secondary" onClick={clear} disabled={pending || !messages.length}><Trash2 size={15} /> Clear</Button>
      </div>
    </div>
    <FlowSteps current={3} />

    {backendStale && <div className="api-feedback api-error" role="alert">
      <span>The backend is running older code, so new settings such as the similarity threshold are not saved. Stop the backend and start it again with <code>uvicorn api:app --reload</code>, then refresh this page.</span>
    </div>}
    {!backendStale && !settings.similarity_threshold && <div className="wf-threshold-hint" role="status">
      <span>The similarity threshold is off for this document (it was built before the setting existed), so weak matches still reach the LLM.</span>
      <Button size="sm" variant="secondary" onClick={() => saveSettings({ similarity_threshold: 0.5 })}>Use 0.5 (recommended)</Button>
    </div>}

    {showSettings && models && <div className="card wf-panel wf-settings-panel">
      <Field label="LLM" hint="Switch models any time; the index stays the same.">
        <SelectInput value={settings.llm_model} onChange={(event) => saveSettings({ llm_model: event.target.value })}>
          {models.llms.map((model) => <option key={model.name} value={model.name}>{model.display_name}</option>)}
        </SelectInput>
      </Field>
      <RetrievalSettings compact value={{ rerank: false, rerank_top_n: settings.top_k, similarity_threshold: 0, ...settings }} onChange={changeRetrieval} />
      <p className="wf-note">These apply right away. To change the embedding model or chunking, <Link className="text-link" to={`/documents/${id}/configure`}>rebuild the index</Link>.</p>
    </div>}

    <div className="wf-chat-layout" ref={layoutRef} style={layoutHeight ? { height: layoutHeight } : undefined}>
      <section className="chat-panel wf-chat-panel">
        <div className="chat-messages" ref={scrollRef} onScroll={onScroll}>
          {!messages.length && <div className="chat-empty">
            <span className="assistant-avatar"><Sparkles size={15} /></span>
            <strong>Ask anything about {workspace.file_name}</strong>
            <p>Answers use only this document and cite the passages they come from.</p>
            <div className="wf-starters">{STARTERS.map((text) => <button key={text} type="button" onClick={() => send(text)}>{text}</button>)}</div>
          </div>}
          {messages.map((message) => <div className={`message-row message-${message.role}`} key={message.id}>
            {message.role === 'assistant' && <span className="assistant-avatar"><Sparkles size={15} /></span>}
            <div className="message-content">
              <div className="message-meta">
                <strong>{message.role === 'assistant' ? (message.settings?.llm_model || 'Assistant') : 'You'}</strong>
                {message.timings && <span className="latency-label" title={`Retrieval ${message.timings.retrieval_ms} ms · generation ${message.timings.generation_ms} ms`}><Clock3 size={11} /> {(message.timings.total_ms / 1000).toFixed(1)} s</span>}
              </div>
              <div className={cx('message-bubble', message.role === 'user' && 'user-bubble', 'wf-bubble')}>
                {message.role === 'assistant'
                  ? (message.content ? <AnswerText text={message.content} onCite={(number) => setSelected({ messageId: message.id, number })} /> : <span className="send-spinner" />)
                  : message.content}
                {message.streaming && message.content && <span className="stream-caret" />}
                {message.stopped && <em className="wf-muted"> (stopped)</em>}
              </div>
              {message.role === 'assistant' && message.sources?.length > 0 && !message.streaming && <div className="wf-source-row">
                <button type="button" className="wf-link-button" onClick={() => setSelected({ messageId: message.id, number: null })}><BookOpen size={12} /> {message.sources.filter((source) => source.cited).length || message.sources.length} sources</button>
                <button type="button" className="wf-link-button" aria-label="Copy answer" onClick={() => navigator.clipboard?.writeText(message.content).then(() => notify('Answer copied.'))}><Copy size={12} /></button>
              </div>}
            </div>
          </div>)}
          {!pinned && messages.length > 0 && <button type="button" className="wf-jump" onClick={() => { setPinned(true); scrollToLatest() }}>↓ Jump to latest</button>}
        </div>
        {error && <div className="api-feedback api-error chat-error" role="alert">{error}</div>}
        <form className="chat-input-area" onSubmit={(event) => { event.preventDefault(); send() }}>
          <div className="chat-input-wrap">
            <textarea value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send() } }} placeholder={`Ask about ${workspace.file_name}…`} rows="1" aria-label="Ask a question" maxLength={4000} />
            <div className="chat-input-tools">
              <span><Sparkles size={13} /> Follow-up questions use the last few turns as context</span>
              <div>
                {pending
                  ? <button type="button" className="send-button" aria-label="Stop" onClick={() => abortRef.current?.abort()}><Square size={14} /></button>
                  : <button type="submit" className="send-button" disabled={!question.trim()} aria-label="Send question"><ArrowUp size={16} /></button>}
              </div>
            </div>
          </div>
        </form>
      </section>

      <aside className="wf-sources">
        <div className="retrieval-label">SOURCES {activeSources.length > 0 && <Badge tone="green">{activeSources.length}</Badge>}</div>
        {activeMessage?.retrieval && <p className="wf-muted wf-retrieval-info">
          Retrieved {activeMessage.retrieval.retrieved} · {activeMessage.retrieval.above_threshold} above threshold · {activeMessage.retrieval.reranked ? `reranked, kept ${activeMessage.retrieval.kept}` : `kept ${activeMessage.retrieval.kept}`}
          {activeMessage.retrieval.rerank_error && <><br /><span className="wf-warn">{activeMessage.retrieval.rerank_error}</span></>}
        </p>}
        {!activeSources.length && <p className="history-empty">Sources for an answer appear here. Click a number in an answer to jump to its passage.</p>}
        {activeSources.map((source) => <div key={source.number} title="Click to expand or collapse" onClick={() => setOpenSources((current) => ({ ...current, [source.number]: !current[source.number] }))} className={cx('wf-source', source.cited && 'wf-source-cited', selected?.number === source.number && 'wf-source-selected', openSources[source.number] && 'wf-source-open')} ref={(node) => { if (node && selected?.number === source.number) node.scrollIntoView({ block: 'nearest', behavior: 'smooth' }) }}>
          <div className="wf-source-head">
            <span className="wf-cite wf-cite-static">{source.number}</span>
            <strong>{source.location || 'Document'}</strong>
            <small>{source.similarity.toFixed(2)} sim{source.rerank_score !== undefined ? ` · ${source.rerank_score.toFixed(1)} rerank` : ''}</small>
          </div>
          <p>{source.text}</p>
          {source.cited === false && <small className="wf-muted">Retrieved but not cited</small>}
        </div>)}
      </aside>
    </div>
  </>
}
