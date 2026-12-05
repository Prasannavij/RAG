import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useOutletContext } from 'react-router-dom'
import { FileText, MessageSquareText, RefreshCw, Settings2, Trash2, UploadCloud } from 'lucide-react'
import { deleteWorkspace, getWorkspaceOptions, listWorkspaces, uploadDocument } from '../../workspacesApi.js'
import { Badge, Button, Card, EmptyState, PageHeading, ProgressBar } from '../../components/ui.jsx'
import FlowSteps from '../../components/FlowSteps.jsx'
import { cx, formatBytes } from '../../utils/format.js'
import '../../styles/workspaces.css'

const statusTone = { uploaded: 'yellow', building: 'blue', ready: 'green', failed: 'red' }
const statusLabel = { uploaded: 'Needs setup', building: 'Indexing', ready: 'Ready', failed: 'Failed' }

export default function Documents() {
  const { notify } = useOutletContext()
  const navigate = useNavigate()
  const inputRef = useRef(null)
  const [options, setOptions] = useState(null)
  const [workspaces, setWorkspaces] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [upload, setUpload] = useState(null) // { name, progress, stage }

  const load = useCallback(async () => {
    try {
      const [nextOptions, nextWorkspaces] = await Promise.all([getWorkspaceOptions(), listWorkspaces()])
      setOptions(nextOptions)
      setWorkspaces(nextWorkspaces)
      setError('')
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])
  useEffect(() => {
    if (!workspaces.some((item) => item.status === 'building')) return undefined
    const timer = window.setInterval(load, 2000)
    return () => window.clearInterval(timer)
  }, [workspaces, load])

  const extensions = options?.extensions || ['.pdf', '.docx', '.txt', '.md', '.html']

  const startUpload = async (file) => {
    if (!file || upload) return
    const extension = `.${file.name.split('.').pop()?.toLowerCase()}`
    if (!extensions.includes(extension)) {
      notify(`${file.name}: ${extension} files are not supported.`, 'error')
      return
    }
    if (options && file.size > options.max_upload_mb * 1024 * 1024) {
      notify(`${file.name} is larger than ${options.max_upload_mb} MB.`, 'error')
      return
    }
    setUpload({ name: file.name, progress: 0, stage: 'Uploading' })
    try {
      const workspace = await uploadDocument(file, (progress) => setUpload((current) => current && ({
        ...current, progress, stage: progress >= 100 ? 'Extracting text' : 'Uploading',
      })))
      notify(`${file.name} uploaded. Choose how to index it.`)
      navigate(`/documents/${workspace.id}/configure`)
    } catch (uploadError) {
      notify(uploadError.message, 'error')
      setUpload(null)
    }
  }

  const onDrop = (event) => {
    event.preventDefault()
    setDragging(false)
    startUpload(event.dataTransfer.files?.[0])
  }

  const remove = async (workspace) => {
    if (!window.confirm(`Delete "${workspace.file_name}", its vector index and chat history? This cannot be undone.`)) return
    try {
      await deleteWorkspace(workspace.id)
      notify('Document deleted.')
      load()
    } catch (deleteError) {
      notify(deleteError.message, 'error')
    }
  }

  return <>
    <PageHeading
      eyebrow="DOCUMENT CHAT"
      title="Your documents"
      description="Upload a document, choose the models and chunking, build its own vector index, then chat with it."
      actions={<Button variant="secondary" onClick={load}><RefreshCw size={15} /> Refresh</Button>}
    />
    <FlowSteps current={0} />

    <Card
      className={cx('wf-dropzone', dragging && 'wf-dropzone-active', upload && 'wf-dropzone-busy')}
      onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      <input ref={inputRef} type="file" hidden accept={extensions.join(',')} onChange={(event) => { startUpload(event.target.files?.[0]); event.target.value = '' }} />
      <span className="wf-drop-icon"><UploadCloud size={26} /></span>
      {upload ? <div className="wf-upload-progress">
        <strong>{upload.stage} {upload.name}…</strong>
        <ProgressBar value={upload.progress} />
        <small>{upload.progress < 100 ? `${upload.progress}%` : 'Reading the document and checking it has text'}</small>
      </div> : <>
        <strong>Drop a document here</strong>
        <span>or</span>
        <Button onClick={() => inputRef.current?.click()}>Choose a file</Button>
        <small>{(options?.supported_formats || ['PDF', 'Word', 'Text', 'Markdown', 'HTML']).join(', ')} · up to {options?.max_upload_mb ?? 50} MB</small>
      </>}
    </Card>

    {error && <div className="api-feedback api-error" role="alert"><span>{error}</span><Button variant="secondary" size="sm" onClick={load}>Retry</Button></div>}

    <div className="wf-section-head"><h2>Documents <span>{loading ? '…' : workspaces.length}</span></h2></div>
    {!loading && !workspaces.length && !error && <Card><EmptyState icon={FileText} title="No documents yet" description="Upload your first document above to start." /></Card>}
    <div className="wf-doc-grid">
      {workspaces.map((workspace) => (
        <Card key={workspace.id} className="wf-doc-card">
          <div className="wf-doc-top">
            <span className="wf-doc-icon"><FileText size={18} /></span>
            <div className="wf-doc-title">
              <strong title={workspace.file_name}>{workspace.file_name}</strong>
              <small>{workspace.format} · {formatBytes(workspace.size_bytes)} · {workspace.document?.units} {workspace.document?.unit_label}</small>
            </div>
            <Badge tone={statusTone[workspace.status]}>{statusLabel[workspace.status] || workspace.status}</Badge>
          </div>
          {workspace.status === 'building' && workspace.progress?.total > 0 && <ProgressBar value={(workspace.progress.done / workspace.progress.total) * 100} color="blue" />}
          {workspace.status === 'failed' && <p className="wf-error-text">{workspace.error}</p>}
          {workspace.index && <dl className="wf-settings-mini">
            <div><dt>Embedding</dt><dd>{workspace.index.embedding_model.replace(':latest', '')}</dd></div>
            <div><dt>LLM</dt><dd>{workspace.chat_settings?.llm_model}</dd></div>
            <div><dt>Chunks</dt><dd>{workspace.index.chunk_count} × {workspace.index.chunk_size}/{workspace.index.chunk_overlap}</dd></div>
          </dl>}
          <div className="wf-doc-actions">
            {workspace.status === 'ready' && <Button size="sm" onClick={() => navigate(`/documents/${workspace.id}/chat`)}><MessageSquareText size={14} /> Chat</Button>}
            <Link className="button button-secondary button-sm" to={`/documents/${workspace.id}/configure`}><Settings2 size={14} /> {workspace.index ? 'Rebuild' : 'Set up'}</Link>
            <button type="button" className="icon-button wf-delete" aria-label={`Delete ${workspace.file_name}`} onClick={() => remove(workspace)} disabled={workspace.status === 'building'}><Trash2 size={15} /></button>
          </div>
        </Card>
      ))}
    </div>
  </>
}
