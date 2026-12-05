import { useCallback, useEffect, useState } from 'react'
import {
  Bot, ChevronRight, Database, FileCog, Layers3, SearchCheck, SlidersHorizontal, Sparkles,
} from 'lucide-react'
import { getConfiguration } from '../../api.js'
import { Badge, Button, Card, PageHeading } from '../../components/ui.jsx'

const sections = [
  { id: 'document', label: 'Document processing', icon: FileCog, description: 'Supported source files and ingestion mode.' },
  { id: 'chunking', label: 'Chunking', icon: Layers3, description: 'Text splitting settings used during ingestion.' },
  { id: 'embeddings', label: 'Embeddings', icon: Sparkles, description: 'The model used to embed documents and queries.' },
  { id: 'vector', label: 'Vector database', icon: Database, description: 'The active vector store and collection.' },
  { id: 'retrieval', label: 'Retrieval', icon: SearchCheck, description: 'Similarity search parameters applied to queries.' },
  { id: 'reranking', label: 'Reranking', icon: SlidersHorizontal, description: 'The second-stage ranking model used by the pipeline.' },
  { id: 'generation', label: 'LLM generation', icon: Bot, description: 'The model and sampling settings used for answers.' },
]

function displayLabel(value) {
  return value.replace(/_/g, ' ')
}

function displayValue(value) {
  if (Array.isArray(value)) return value.join(', ')
  if (typeof value === 'boolean') return value ? 'Enabled' : 'Disabled'
  if (typeof value === 'number' && value >= 0 && value <= 1) return String(value)
  return String(value)
}

export default function Configuration() {
  const [configuration, setConfiguration] = useState(null)
  const [activeSection, setActiveSection] = useState('document')
  const [error, setError] = useState('')

  const loadConfiguration = useCallback(async () => {
    setError('')
    try {
      setConfiguration(await getConfiguration())
    } catch (requestError) {
      setError(requestError.message)
    }
  }, [])

  useEffect(() => { loadConfiguration() }, [loadConfiguration])

  const section = sections.find((item) => item.id === activeSection)
  const Icon = section.icon
  const values = configuration?.[activeSection]

  return <>
    <PageHeading eyebrow="BACKEND RUNTIME" title="RAG Configuration" description="Inspect the settings currently used by the connected RAG pipeline." />
    <div className="config-status-row"><span><i /> Backend-managed settings</span><span>Values are read from the Python backend and cannot be changed here.</span><Badge tone="violet">READ ONLY</Badge></div>
    {error && <div className="api-feedback api-error" role="alert"><span>{error}</span><Button variant="secondary" size="sm" onClick={loadConfiguration}>Retry</Button></div>}
    <div className="config-layout">
      <aside className="config-nav">
        <div className="config-nav-caption">PIPELINE</div>
        {sections.map(({ id, label, icon: SectionIcon }) => <button key={id} className={`config-nav-item ${activeSection === id ? 'config-nav-active' : ''}`} onClick={() => setActiveSection(id)}><SectionIcon size={16} /><span>{label}</span>{activeSection === id && <ChevronRight size={14} />}</button>)}
      </aside>
      <div className="config-content">
        <Card className="config-panel">
          <div className="config-panel-heading"><span className={`config-section-icon config-${activeSection}`}><Icon size={18} /></span><div><h2>{section.label}</h2><p>{section.description}</p></div><Badge tone="green">ACTIVE</Badge></div>
          {error ? <div className="api-loading">Backend settings are unavailable.</div> : !configuration ? <div className="api-loading">Loading backend settings…</div> : <div className="runtime-value-grid">
            {Object.entries(values || {}).map(([key, value]) => <div className="runtime-value" key={key}><span>{displayLabel(key)}</span><strong>{displayValue(value)}</strong></div>)}
          </div>}
        </Card>
        {configuration && <div className="config-capabilities"><strong>Capability status</strong><span>Document upload: {configuration.capabilities.document_upload ? 'available' : 'not exposed'}</span><span>Evaluation: {configuration.capabilities.evaluation ? 'available' : 'not implemented'}</span><span>Monitoring history: {configuration.capabilities.monitoring_history ? 'available' : 'not recorded'}</span></div>}
      </div>
    </div>
  </>
}
