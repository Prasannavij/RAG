import { useEffect, useMemo, useRef, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import {
  ArrowUp, BookOpen, Clock3, Copy, FileText, MoreHorizontal, Plus,
  Settings2, Sparkles, X,
} from 'lucide-react'
import { getConfiguration, queryRag } from '../../api.js'
import { Badge, Button } from '../../components/ui.jsx'

function sourceKey(source) {
  return `${source.source}-${source.page}-${source.chunk_id}`
}

export default function Playground() {
  const { notify } = useOutletContext()
  const [configuration, setConfiguration] = useState(null)
  const [configurationError, setConfigurationError] = useState('')
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [pending, setPending] = useState(false)
  const [queryError, setQueryError] = useState('')
  const [previewSource, setPreviewSource] = useState(null)
  const [showConfig, setShowConfig] = useState(true)
  const scrollRef = useRef(null)

  useEffect(() => {
    let active = true
    getConfiguration().then((result) => {
      if (active) setConfiguration(result)
    }).catch((error) => {
      if (active) setConfigurationError(error.message)
    })
    return () => { active = false }
  }, [])

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, pending])

  const latestSources = useMemo(() => {
    const latestAnswer = [...messages].reverse().find((message) => message.role === 'assistant')
    return latestAnswer?.sources || []
  }, [messages])

  const sendQuestion = async (event) => {
    event?.preventDefault()
    const text = question.trim()
    if (!text || pending) return

    setMessages((current) => [...current, {
      id: `user-${Date.now()}`, role: 'user', content: text, time: 'Just now',
    }])
    setQuestion('')
    setQueryError('')
    setPending(true)
    try {
      const result = await queryRag(text)
      setMessages((current) => [...current, {
        id: `assistant-${Date.now()}`,
        role: 'assistant',
        content: result.answer,
        time: 'Just now',
        sources: result.sources,
        latency: result.latency_ms,
      }])
    } catch (error) {
      setQueryError(error.message)
      notify(`Query failed: ${error.message}`, 'error')
    } finally {
      setPending(false)
    }
  }

  const startNewChat = () => {
    if (pending) return
    setMessages([])
    setQueryError('')
    setPreviewSource(null)
  }

  const copyResponse = async (content) => {
    if (!navigator.clipboard) {
      notify('Clipboard access is unavailable in this browser.', 'error')
      return
    }
    try {
      await navigator.clipboard.writeText(content)
      notify('Response copied.')
    } catch (error) {
      notify(`Could not copy the response: ${error.message}`, 'error')
    }
  }

  return <>
    <div className="playground-heading">
      <div><div className="eyebrow">TEST YOUR PIPELINE</div><h1>RAG Playground</h1><p>Ask questions against the connected Chroma collection and inspect the retrieved sources.</p></div>
      <div className="playground-heading-actions">
        <div className="base-picker"><BookOpen size={15} /><strong>{configuration?.vector.collection || 'Loading collection…'}</strong></div>
        <Button variant="secondary" onClick={startNewChat} disabled={pending}><Plus size={15} /> New chat</Button>
      </div>
    </div>
    <div className="playground-layout">
      <aside className="chat-history">
        <div className="chat-history-title"><span>THIS SESSION</span><button aria-label="New conversation" className="icon-button" onClick={startNewChat} disabled={pending}><Plus size={15} /></button></div>
        {messages.some((message) => message.role === 'user')
          ? <div className="history-item history-active"><MessageIcon /><span>{messages.find((message) => message.role === 'user')?.content}</span></div>
          : <p className="history-empty">Questions in this session will appear here.</p>}
        <div className="history-tip"><Sparkles size={15} /><strong>Source-grounded answers</strong><p>Responses and cited passages come from the connected backend query pipeline.</p></div>
      </aside>
      <section className="chat-panel">
        <div className="chat-topline"><div><span className="chat-status-dot" /><strong>{configuration?.vector.collection || 'RAG backend'}</strong><span className="topline-separator">·</span><span>{messages.length} messages</span></div><button className="icon-button" aria-label="Conversation details" title="Only the current browser session is shown"><MoreHorizontal size={18} /></button></div>
        <div className="chat-messages" ref={scrollRef}>
          {!messages.length && !pending && <div className="chat-empty"><span className="assistant-avatar"><Sparkles size={15} /></span><strong>Ask a question about your indexed PDFs</strong><p>The backend returns an answer and the passages that were used to generate it.</p></div>}
          {messages.map((message) => <div className={`message-row message-${message.role}`} key={message.id}>
            {message.role === 'assistant' && <span className="assistant-avatar"><Sparkles size={15} /></span>}
            <div className="message-content">
              <div className="message-meta"><strong>{message.role === 'assistant' ? 'RAG Assistant' : 'You'}</strong><time>{message.time}</time>{message.role === 'assistant' && Number.isFinite(message.latency) && <span className="latency-label"><Clock3 size={11} /> {message.latency.toFixed(0)} ms</span>}</div>
              <div className={`message-bubble ${message.role === 'user' ? 'user-bubble' : ''}`}>{message.content}</div>
              {message.role === 'assistant' && message.sources?.length > 0 && <div className="message-sources">
                <div className="source-list-heading"><span><BookOpen size={13} /> Retrieved sources</span><span>{message.sources.length} chunks</span></div>
                {message.sources.map((source, index) => <button className={`source-card ${previewSource && sourceKey(previewSource) === sourceKey(source) ? 'source-selected' : ''}`} key={sourceKey(source)} onClick={() => setPreviewSource(source)}>
                  <span className="source-index">{index + 1}</span><span className="source-copy"><strong>{source.source}</strong><small>Page {source.page} · Chunk {source.chunk_id}</small></span><span className="source-score">{source.similarity.toFixed(2)}<small>cosine similarity</small></span>
                </button>)}
                <div className="answer-actions"><span>{configuration?.generation.model || 'Configured generation model'}</span><div><button aria-label="Copy response" onClick={() => copyResponse(message.content)}><Copy size={14} /></button></div></div>
              </div>}
            </div>
          </div>)}
          {pending && <div className="message-row message-assistant"><span className="assistant-avatar"><Sparkles size={15} /></span><div className="message-content"><div className="message-meta"><strong>RAG Assistant</strong><span>Querying backend…</span></div><div className="message-bubble"><span className="send-spinner" /></div></div></div>}
        </div>
        {queryError && <div className="api-feedback api-error chat-error" role="alert">{queryError}</div>}
        <form className="chat-input-area" onSubmit={sendQuestion}>
          <div className="chat-input-wrap"><textarea value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendQuestion() } }} placeholder="Ask a question about your documents…" rows="1" aria-label="Ask a question" maxLength={4000} /><div className="chat-input-tools"><span><Sparkles size={13} /> Answers use the configured similarity threshold</span><div><kbd>↵</kbd> send <button type="submit" className="send-button" disabled={!question.trim() || pending} aria-label="Send question">{pending ? <span className="send-spinner" /> : <ArrowUp size={16} />}</button></div></div></div>
          <small className="chat-disclaimer">Verify important answers against the cited source passages.</small>
        </form>
      </section>
      <aside className={`retrieval-sidebar ${showConfig ? '' : 'retrieval-sidebar-closed'}`}>
        <div className="retrieval-heading"><div><Settings2 size={16} /><strong>Runtime details</strong></div><button className="icon-button" aria-label="Toggle runtime details" onClick={() => setShowConfig(!showConfig)}><X size={15} /></button></div>
        {showConfig && <div className="retrieval-body">
          {configurationError && <div className="api-feedback api-error">{configurationError}</div>}
          {configuration && <div className="retrieval-block"><div className="retrieval-label">ACTIVE CONFIGURATION</div>
            <ConfigItem label="Retrieval" value={configuration.retrieval.method} />
            <ConfigItem label="Top-K" value={`${configuration.retrieval.top_k} chunks`} />
            <ConfigItem label="Similarity threshold" value={configuration.retrieval.similarity_threshold} />
            <ConfigItem label="Reranker" value={configuration.reranking.enabled ? configuration.reranking.model : 'Off'} />
            <ConfigItem label="Embedding model" value={configuration.embeddings.model} />
            <ConfigItem label="Generation model" value={configuration.generation.model} />
          </div>}
          <div className="retrieval-block"><div className="retrieval-label">RETRIEVED CHUNKS <Badge tone={latestSources.length ? 'green' : 'slate'}>{latestSources.length} found</Badge></div>
            {latestSources.map((source, index) => <button key={sourceKey(source)} className={`retrieved-chunk ${previewSource && sourceKey(previewSource) === sourceKey(source) ? 'chunk-selected' : ''}`} onClick={() => setPreviewSource(source)}><div className="retrieved-title"><span>{index + 1}</span><strong>{source.source}</strong></div><small>Page {source.page} <span>·</span> Similarity <b>{source.similarity.toFixed(2)}</b></small><p>{source.text.slice(0, 110)}{source.text.length > 110 ? '…' : ''}</p></button>)}
            {!latestSources.length && <p className="history-empty">Run a query to inspect retrieved passages.</p>}
          </div>
          {previewSource && <div className="retrieval-block preview-block"><div className="retrieval-label">PASSAGE PREVIEW <button className="icon-button" aria-label="Close passage preview" onClick={() => setPreviewSource(null)}><X size={13} /></button></div><strong>{previewSource.source}</strong><small>Page {previewSource.page} · Similarity {previewSource.similarity.toFixed(2)}</small><p>“{previewSource.text}”</p></div>}
        </div>}
      </aside>
    </div>
  </>
}

function ConfigItem({ label, value }) {
  return <div className="retrieval-config-item"><span>{label}</span><strong>{String(value)}</strong></div>
}

function MessageIcon() {
  return <span className="history-message-icon"><FileText size={14} /></span>
}
