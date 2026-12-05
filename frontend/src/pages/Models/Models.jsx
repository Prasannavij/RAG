import { useCallback, useEffect, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import { Brain, Download, RefreshCw, Terminal, Waypoints } from 'lucide-react'
import { getModels, pullModel } from '../../workspacesApi.js'
import { Badge, Button, Card, PageHeading, ProgressBar } from '../../components/ui.jsx'
import { formatBytes } from '../../utils/format.js'
import '../../styles/workspaces.css'

export default function Models() {
  const { notify } = useOutletContext()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [pulls, setPulls] = useState({}) // name -> { status, percent }

  const load = useCallback(async () => {
    try {
      setData(await getModels())
      setError('')
    } catch (loadError) {
      setError(loadError.message)
    }
  }, [])
  useEffect(() => { load() }, [load])

  const download = async (name) => {
    setPulls((current) => ({ ...current, [name]: { status: 'starting', percent: 0 } }))
    try {
      await pullModel(name, (event) => {
        if (event.status === 'error') throw new Error(event.error)
        setPulls((current) => ({ ...current, [name]: {
          status: event.status, percent: event.total ? Math.round((event.completed / event.total) * 100) : current[name]?.percent || 0,
        } }))
      })
      notify(`${name} downloaded.`)
      load()
    } catch (pullError) {
      notify(`${name}: ${pullError.message}`, 'error')
    } finally {
      setPulls((current) => { const next = { ...current }; delete next[name]; return next })
    }
  }

  return <>
    <PageHeading
      eyebrow="LOCAL MODELS"
      title="Models"
      description="Models installed in Ollama, and the small models this app recommends for RAG."
      actions={<Button variant="secondary" onClick={load}><RefreshCw size={15} /> Refresh</Button>}
    />
    {error && <div className="api-feedback api-error" role="alert">{error}</div>}
    {data && !data.ollama_available && <div className="api-feedback api-error" role="alert">Ollama is not reachable ({data.error}). Install it from ollama.com and start it.</div>}

    <Card className="wf-panel wf-setup-card">
      <h3><Terminal size={16} /> Download everything with one command</h3>
      <p>From the project folder, with Ollama running:</p>
      <pre>python scripts/setup_models.py --profile recommended</pre>
      <p className="wf-note">Profiles: <code>minimal</code> (gemma3:1b + nomic-embed-text, about 1 GB), <code>recommended</code> (about 8.5 GB), <code>all</code> (about 17 GB). Add <code>--list</code> to see what is installed, or <code>--dry-run</code> to preview.</p>
    </Card>

    {data && ['llm', 'embedding'].map((kind) => {
      const installed = kind === 'llm' ? data.llms : data.embeddings
      const missing = data.catalog[kind].filter((item) => !item.installed)
      return <section key={kind} className="wf-model-section">
        <div className="wf-section-head"><h2>{kind === 'llm' ? <Brain size={17} /> : <Waypoints size={17} />} {kind === 'llm' ? 'LLMs' : 'Embedding models'} <span>{installed.length} installed</span></h2></div>
        <div className="wf-model-grid">
          {installed.map((model) => <Card key={model.name} className="wf-model-card">
            <div className="wf-model-top"><strong>{model.display_name}</strong><Badge tone="green">Installed</Badge></div>
            <small>{[model.family, model.parameter_size, model.quantization, formatBytes(model.size_bytes)].filter(Boolean).join(' · ')}</small>
            {model.dimensions && <small>{model.dimensions} dimensions · {model.context_tokens} token context</small>}
            {model.thinking && <Badge tone="violet">thinking model</Badge>}
            {model.notes && <p>{model.notes}</p>}
          </Card>)}
          {missing.map((item) => {
            const pull = pulls[item.name]
            return <Card key={item.name} className="wf-model-card wf-model-missing">
              <div className="wf-model-top"><strong>{item.name}</strong><Badge tone="slate">Not installed</Badge></div>
              <small>{item.family} · {item.params} · ~{item.approx_size_gb} GB</small>
              {item.notes && <p>{item.notes}</p>}
              {pull ? <div className="wf-pull"><ProgressBar value={pull.percent} color="blue" /><small>{pull.status} {pull.percent ? `${pull.percent}%` : ''}</small></div>
                : <Button size="sm" variant="secondary" onClick={() => download(item.name)} disabled={!data.ollama_available}><Download size={14} /> Download</Button>}
            </Card>
          })}
        </div>
      </section>
    })}
  </>
}
