import { useCallback, useEffect, useMemo, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import {
  File, FileArchive, FileImage, FileSpreadsheet, FileStack, FileText,
  Filter, Info, MoreHorizontal, Search, Trash2,
} from 'lucide-react'
import {
  deleteDocumentIndex, deleteDocumentPermanently, deleteDocumentSource,
  getDocuments, getStats,
} from '../../api.js'
import { Badge, Button, Card, EmptyState, Modal, PageHeading } from '../../components/ui.jsx'
import { formatBytes } from '../../utils/format.js'

const formatColors = {
  PDF: 'red', DOCX: 'blue', DOC: 'blue', XLSX: 'mint', XLS: 'mint',
  CSV: 'mint', TXT: 'slate', MD: 'violet', PPTX: 'orange', HTML: 'orange',
  JSON: 'yellow', XML: 'yellow', PNG: 'pink', JPG: 'pink', JPEG: 'pink',
  TIFF: 'pink', EPUB: 'violet',
}

function getFormatIcon(format) {
  if (['XLSX', 'XLS', 'CSV'].includes(format)) return FileSpreadsheet
  if (['PNG', 'JPG', 'JPEG', 'TIFF'].includes(format)) return FileImage
  if (format === 'EPUB') return FileArchive
  if (['PDF', 'DOC', 'DOCX', 'TXT', 'MD'].includes(format)) return FileText
  return File
}

export default function KnowledgeBase() {
  const { notify } = useOutletContext()
  const [documents, setDocuments] = useState([])
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState('All statuses')
  const [detail, setDetail] = useState(null)
  const [busyDocumentId, setBusyDocumentId] = useState('')

  const loadData = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const [nextStats, nextDocuments] = await Promise.all([getStats(), getDocuments()])
      setStats(nextStats)
      setDocuments(nextDocuments)
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { loadData() }, [loadData])

  const visibleDocuments = useMemo(() => documents.filter((document) => {
    const matchesSearch = `${document.name} ${document.format}`.toLowerCase().includes(search.toLowerCase())
    return matchesSearch && (statusFilter === 'All statuses' || document.status === statusFilter)
  }), [documents, search, statusFilter])

  const runDocumentAction = async (document, action) => {
    const prompts = {
      source: 'Delete the original PDF? Its indexed chunks will remain available for RAG queries.',
      index: 'Remove this document from the vector index? The original PDF will remain available.',
      permanent: 'Delete this document and all its indexed chunks? This operation cannot be undone.',
    }
    if (!window.confirm(prompts[action])) return

    setBusyDocumentId(document.document_id)
    try {
      const operation = {
        source: deleteDocumentSource,
        index: deleteDocumentIndex,
        permanent: deleteDocumentPermanently,
      }[action]
      const result = await operation(document.document_id)
      if (!result.success) {
        notify(result.message || 'The deletion was only partially completed.', 'error')
      } else if (action === 'index') {
        notify(`Removed ${result.deleted_chunks} indexed chunk${result.deleted_chunks === 1 ? '' : 's'}.`)
      } else if (action === 'permanent') {
        notify(`Document deleted. Removed ${result.deleted_chunks} indexed chunk${result.deleted_chunks === 1 ? '' : 's'}${result.source_already_missing ? '; source file was already missing.' : '.'}`)
      } else {
        notify(result.source_already_missing ? 'The source PDF was already missing.' : 'Source PDF deleted; indexed chunks were kept.')
      }
    } catch (requestError) {
      notify(requestError.message, 'error')
    } finally {
      await loadData()
      setBusyDocumentId('')
    }
  }

  return <>
    <PageHeading eyebrow="INDEXED CONTENT" title="Knowledge Base" description="Browse the source files currently represented in the backend vector collection." />
    {error && <div className="api-feedback api-error" role="alert"><span>{error}</span><Button variant="secondary" size="sm" onClick={loadData}>Retry</Button></div>}
    <div className="kb-overview">
      <div className="kb-overview-main"><div className="kb-overview-icon"><FileStack size={19} /></div><div><span>VECTOR COLLECTION</span><strong>{stats?.collection ?? '—'}</strong><small>Active ChromaDB collection</small></div></div>
      <div className="kb-overview-stat"><span>Indexed documents</span><strong>{stats?.documents ?? '—'}</strong><small>Source files in the index</small></div>
      <div className="kb-overview-stat"><span>Indexed chunks</span><strong>{stats?.chunks?.toLocaleString() ?? '—'}</strong><small>Stored vector records</small></div>
      <div className="kb-overview-stat"><span>Source PDFs</span><strong>{stats?.source_files ?? '—'}</strong><small>Files currently in documents/</small></div>
    </div>
    {stats?.unidentified_chunks > 0 && <div className="api-feedback" role="status">{stats.unidentified_chunks} vector records have no safely identifiable PDF source. They are retained and cannot be removed through document actions.</div>}
    {documents.some((document) => document.legacy_metadata) && <div className="api-feedback" role="status">Some indexed records predate document hashes. Their association uses the stored PDF filename; the original file contents cannot be verified.</div>}
    <div className="knowledge-layout">
      <aside className="knowledge-aside">
        <div className="kb-side-heading"><strong>Collection</strong></div>
        <div className="collection-link collection-active"><span className="collection-icon all-icon"><FileStack size={15} /></span><span className="collection-name">{stats?.collection ?? 'Loading…'}</span><small>{stats?.documents ?? '—'}</small></div>
        <div className="storage-box"><div><span>Embedding model</span></div><strong>{stats?.embedding_model ?? '—'}</strong><small>{stats?.vector_store ?? 'Vector store'}</small></div>
      </aside>
      <div className="knowledge-main">
        <Card className="upload-card read-only-note">
          <Info size={18} />
          <div className="upload-copy"><strong>PDF ingestion uses the backend CLI</strong><span>Only PDF files in the configured documents directory are ingested. Use each document’s Actions menu to manage its source file and indexed chunks separately.</span></div>
        </Card>
        <div className="document-toolbar">
          <div><h2>Documents <span>{loading ? '…' : visibleDocuments.length}</span></h2><p>Filesystem PDFs and indexed sources are shown with their verified state.</p></div>
          <div className="document-filters">
            <label className="table-search"><Search size={15} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search documents" aria-label="Search documents" /></label>
            <label className="filter-select"><Filter size={14} /><select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)} aria-label="Filter by status"><option>All statuses</option>{[...new Set(documents.map((document) => document.status))].map((status) => <option key={status}>{status}</option>)}</select></label>
          </div>
        </div>
        <Card className="document-table-card">
          {loading ? <div className="api-loading">Loading indexed documents…</div> : visibleDocuments.length ? <div className="table-scroll"><table className="data-table document-table">
            <thead><tr><th>DOCUMENT</th><th>FORMAT</th><th>SIZE</th><th>PAGES</th><th>CHUNKS</th><th>STATUS</th><th>ACTIONS</th></tr></thead>
            <tbody>{visibleDocuments.map((document) => {
              const Icon = getFormatIcon(document.format)
              return <tr key={document.document_id}>
                <td><button className="document-name" onClick={() => setDetail(document)}><span className={`file-icon file-${formatColors[document.format] || 'slate'}`}><Icon size={16} /></span><span>{document.name}<small>{document.indexed ? stats?.collection : 'Source file only'}</small></span></button></td>
                <td>{document.format ? <Badge tone={formatColors[document.format]}>{document.format}</Badge> : '—'}</td>
                <td className="table-muted">{document.size_bytes == null ? '—' : formatBytes(document.size_bytes)}</td>
                <td className="table-muted">{document.pages ?? '—'}</td>
                <td className="table-muted">{document.chunks.toLocaleString()}</td>
                <td><Badge tone={document.status === 'Indexed' ? 'green' : document.status.startsWith('Source missing') ? 'orange' : 'slate'}>{document.status}</Badge></td>
                <td><details className="document-actions">
                  <summary className="icon-button" aria-label={`Actions for ${document.name}`}>{busyDocumentId === document.document_id ? <span className="actions-spinner" aria-label="Working" /> : <MoreHorizontal size={17} />}</summary>
                  <div className="document-actions-menu">
                    <button type="button" disabled={!document.source_exists || document.ambiguous_source || (document.indexed && !document.source_matches_index) || busyDocumentId === document.document_id} onClick={(event) => { event.currentTarget.closest('details').open = false; runDocumentAction(document, 'source') }}><Trash2 size={13} />Delete source PDF</button>
                    <button type="button" disabled={!document.indexed || busyDocumentId === document.document_id} onClick={(event) => { event.currentTarget.closest('details').open = false; runDocumentAction(document, 'index') }}><Trash2 size={13} />Remove from index</button>
                    <button type="button" className="destructive-action" disabled={document.ambiguous_source || (document.indexed && document.source_exists && !document.source_matches_index) || busyDocumentId === document.document_id} onClick={(event) => { event.currentTarget.closest('details').open = false; runDocumentAction(document, 'permanent') }}><Trash2 size={13} />Delete permanently</button>
                  </div>
                </details></td>
              </tr>
            })}</tbody>
          </table></div> : !error && <EmptyState icon={Search} title="No documents found" description="Add PDF files to the configured documents directory and ingest them using the backend CLI." action={search && <Button variant="secondary" size="sm" onClick={() => setSearch('')}>Clear search</Button>} />}
        </Card>
      </div>
    </div>
    {detail && <Modal title="Document details" description="Only metadata available from the source file and vector index is shown." onClose={() => setDetail(null)}>
      <div className="document-detail">
        <div className={`detail-file-icon file-${formatColors[detail.format] || 'slate'}`}>{(() => { const Icon = getFormatIcon(detail.format); return <Icon size={21} /> })()}</div>
        <h3>{detail.name}</h3><Badge tone={detail.status === 'Indexed' ? 'green' : 'orange'}>{detail.status}</Badge>
        <div className="detail-grid">
          <div><small>FORMAT</small><strong>{detail.format}</strong></div>
          <div><small>FILE SIZE</small><strong>{detail.size_bytes == null ? 'Not available' : formatBytes(detail.size_bytes)}</strong></div>
          <div><small>PAGES</small><strong>{detail.pages ?? 'Not recorded'}</strong></div>
          <div><small>INDEXED CHUNKS</small><strong>{detail.chunks}</strong></div>
          <div><small>COLLECTION</small><strong>{stats?.collection}</strong></div>
          <div><small>DOCUMENT ID</small><strong>{detail.document_id}</strong></div>
        </div>
        <div className="modal-actions"><Button variant="secondary" onClick={() => setDetail(null)}>Close</Button></div>
      </div>
    </Modal>}
  </>
}
