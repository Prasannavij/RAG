import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, Boxes, CheckCircle2, Copy, FileStack, FolderOpen, MessageSquareText, Upload } from 'lucide-react'
import { getWorkspaceOptions, listWorkspaces } from '../../workspacesApi.js'
import { Badge, Button, Card, EmptyState, PageHeading, SectionTitle, StatCard } from '../../components/ui.jsx'
import '../../styles/workspaces.css'
import { formatBytes } from '../../utils/format.js'

const statusTone = { uploaded: 'yellow', building: 'blue', ready: 'green', failed: 'red' }
const statusLabel = { uploaded: 'Needs setup', building: 'Indexing', ready: 'Ready', failed: 'Failed' }

// Overview of the documents uploaded through the Documents page. Each one has its own folder and vector database.
export default function Dashboard() {
  const navigate = useNavigate()
  const [data, setData] = useState({ documents: [], options: null, loading: true, error: '' })

  const loadData = useCallback(async () => {
    setData((current) => ({ ...current, loading: true, error: '' }))
    try {
      const [documents, options] = await Promise.all([listWorkspaces(), getWorkspaceOptions()])
      setData({ documents, options, loading: false, error: '' })
    } catch (error) {
      setData((current) => ({ ...current, loading: false, error: error.message }))
    }
  }, [])

  useEffect(() => { loadData() }, [loadData])

  const { documents, options } = data
  const ready = documents.filter((document) => document.status === 'ready')
  const totalChunks = ready.reduce((sum, document) => sum + (document.index?.chunk_count || 0), 0)
  const storageDir = options?.storage_dir
  const copy = (text) => navigator.clipboard?.writeText(text)

  return <>
    <PageHeading eyebrow="LOCAL RAG WORKSPACE" title="Dashboard" description="Your uploaded documents. Each one has its own folder, its own vector database and its own chat." actions={<Button onClick={() => navigate('/documents')}><Upload size={16} /> Upload document</Button>} />
    {data.error && <div className="api-feedback api-error" role="alert"><span>{data.error}</span><Button variant="secondary" size="sm" onClick={loadData}>Retry</Button></div>}
    <div className="stats-grid">
      <StatCard icon={FileStack} label="Documents" value={data.loading ? '—' : documents.length} hint="Uploaded through the Documents page" accent="violet" />
      <StatCard icon={CheckCircle2} label="Ready to chat" value={data.loading ? '—' : ready.length} hint="Indexed and searchable" accent="mint" />
      <StatCard icon={Boxes} label="Indexed chunks" value={data.loading ? '—' : totalChunks.toLocaleString()} hint="Across all document indexes" accent="blue" />
      <StatCard icon={FolderOpen} label="Vector databases" value={data.loading ? '—' : ready.length} hint="One per document (ChromaDB, FAISS, LanceDB, sqlite-vec or Qdrant)" accent="orange" />
    </div>

    {storageDir && <Card className="dash-storage">
      <FolderOpen size={18} />
      <div>
        <strong>Storage folder</strong>
        <code>{storageDir}</code>
        <small>Each document gets <code>{'<id>'}</code> inside it: the original file, <code>vector_db\</code> (its own index, one subfolder per vector database), <code>manifest.json</code> (settings), <code>parsed.json</code> (extracted text) and <code>chat.jsonl</code> (chat history).</small>
      </div>
      <Button variant="secondary" size="sm" onClick={() => copy(storageDir)}><Copy size={14} /> Copy path</Button>
    </Card>}

    <div className="dashboard-lower-grid">
      <Card className="table-card">
        <SectionTitle title="Documents" subtitle="Every uploaded document with its own index" action={<button className="text-link" onClick={() => navigate('/documents')}>Manage <ArrowRight size={14} /></button>} />
        {data.loading ? <div className="api-loading">Loading documents…</div> : documents.length ? <div className="table-scroll"><table className="data-table">
          <thead><tr><th>DOCUMENT</th><th>FORMAT</th><th>PAGES / SECTIONS</th><th>CHUNKS</th><th>EMBEDDING</th><th>STATUS</th><th /></tr></thead>
          <tbody>{documents.map((document) => <tr key={document.id}>
            <td>
              <span className="recent-upload-name" title={document.source_path}><FileStack size={14} />{document.file_name}</span>
              <small className="dash-path" title="Click to copy the folder path" onClick={() => copy(document.folder)}>{document.index?.collection || `ws_${document.id}`} · {formatBytes(document.size_bytes)}</small>
            </td>
            <td><span className="table-muted">{document.format}</span></td>
            <td className="table-muted">{document.document?.units ?? '—'}</td>
            <td className="table-muted">{document.index?.chunk_count?.toLocaleString() ?? '—'}</td>
            <td className="table-muted">{document.index?.embedding_model?.replace(':latest', '') ?? '—'}</td>
            <td><Badge tone={statusTone[document.status]}>{statusLabel[document.status] || document.status}</Badge></td>
            <td>{document.status === 'ready'
              ? <button className="text-link" onClick={() => navigate(`/documents/${document.id}/chat`)}><MessageSquareText size={13} /> Chat</button>
              : <button className="text-link" onClick={() => navigate(`/documents/${document.id}/configure`)}>Set up</button>}</td>
          </tr>)}</tbody>
        </table></div> : !data.error && <EmptyState icon={FileStack} title="No documents yet" description="Upload a PDF, Word, text, Markdown or HTML file to build its index and chat with it." action={<Button onClick={() => navigate('/documents')}><Upload size={15} /> Upload document</Button>} />}
      </Card>
      <Card className="retrieval-card">
        <SectionTitle title="Runtime capabilities" subtitle="Features currently exposed by this backend" />
        <div className="health-metrics">
          <div><span>Document upload</span><strong><Badge tone="green">{options?.supported_formats?.join(', ') || 'Available'}</Badge></strong></div>
          <div><span>Per-document index</span><strong><Badge tone="green">Available</Badge></strong></div>
          <div><span>Chat with citations</span><strong><Badge tone="green">Available</Badge></strong></div>
          <div><span>Model choice and reranking</span><strong><Badge tone="green">Available</Badge></strong></div>
          <div><span>Evaluation with history</span><strong><Badge tone="green">Available</Badge></strong></div>
          <div><span>Compare two setups</span><strong><Badge tone="green">Available</Badge></strong></div>
          <div><span>Per-question monitoring</span><strong><Badge tone="green">Recorded</Badge></strong></div>
        </div>
        <button className="text-link" onClick={() => navigate('/documents')}>Upload a document <ArrowRight size={14} /></button>
      </Card>
    </div>
  </>
}
