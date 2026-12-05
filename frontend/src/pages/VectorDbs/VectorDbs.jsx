import { useCallback, useEffect, useState } from 'react'
import { Link, useOutletContext } from 'react-router-dom'
import { CheckCircle2, Database, Download, FlaskConical, RefreshCw, Terminal, XCircle } from 'lucide-react'
import { getVectorDbs, installVectorDb, testVectorDb } from '../../workspacesApi.js'
import { Badge, Button, Card, PageHeading } from '../../components/ui.jsx'
import '../../styles/workspaces.css'

// Like the Models page, for vector databases: what is installed, install with one click (pip in the
// backend's own Python), and a self test that builds, queries and deletes a tiny index.
export default function VectorDbs() {
  const { notify } = useOutletContext()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState({})    // key -> 'install' | 'test'
  const [logs, setLogs] = useState({})    // key -> pip output lines
  const [tests, setTests] = useState({})  // key -> self test result

  const load = useCallback(async () => {
    try {
      setData(await getVectorDbs())
      setError('')
    } catch (loadError) {
      setError(loadError.message)
    }
  }, [])
  useEffect(() => { load() }, [load])

  const mark = (key, value) => setBusy((current) => { const next = { ...current }; if (value) next[key] = value; else delete next[key]; return next })

  const install = async (store) => {
    mark(store.key, 'install')
    setLogs((current) => ({ ...current, [store.key]: [] }))
    let final = null
    try {
      await installVectorDb(store.key, (event) => {
        if (event.line) setLogs((current) => ({ ...current, [store.key]: [...(current[store.key] || []), event.line].slice(-200) }))
        if (event.done) final = event
      })
      if (final?.test) setTests((current) => ({ ...current, [store.key]: final.test }))
      if (final?.ok) notify(`${store.name} installed and tested.`)
      else notify(`${store.name}: ${final?.error || 'install failed'}`, 'error')
      load()
    } catch (installError) {
      notify(`${store.name}: ${installError.message}`, 'error')
    } finally {
      mark(store.key, null)
    }
  }

  const test = async (store) => {
    mark(store.key, 'test')
    try {
      const result = await testVectorDb(store.key)
      setTests((current) => ({ ...current, [store.key]: result }))
      notify(result.ok ? `${store.name} works (${result.ms} ms).` : `${store.name}: ${result.error}`, result.ok ? 'success' : 'error')
    } catch (testError) {
      notify(testError.message, 'error')
    } finally {
      mark(store.key, null)
    }
  }

  const installed = data?.stores.filter((s) => s.installed).length || 0

  return <>
    <PageHeading
      eyebrow="LOCAL VECTOR DATABASES"
      title="Vector DBs"
      description="Stores that keep each document's vectors on this computer, no server needed. Pick one per document on its Configure page; Evaluation and Compare can try another."
      actions={<Button variant="secondary" onClick={load}><RefreshCw size={15} /> Refresh</Button>}
    />
    {error && <div className="api-feedback api-error" role="alert">{error}</div>}

    <Card className="wf-panel wf-setup-card">
      <h3><Terminal size={16} /> Install everything with one command</h3>
      <p>From the project folder, with the venv active, then restart the backend:</p>
      <pre>python scripts/setup_vectordbs.py --all</pre>
      <p className="wf-note">Or name the ones you want: <code>python scripts/setup_vectordbs.py faiss qdrant</code>. <code>--list</code> shows what is installed, <code>--check</code> tests the installed ones. On Windows: <code>.\scripts\setup_vectordbs.ps1</code>. The same packages are in <code>requirements-vectordbs.txt</code>.</p>
    </Card>

    {data && <section className="wf-model-section">
      <div className="wf-section-head"><h2><Database size={17} /> Stores <span>{installed} of {data.stores.length} installed</span></h2></div>
      <div className="wf-model-grid">
        {data.stores.map((store) => {
          const result = tests[store.key]
          const log = logs[store.key]
          return <Card key={store.key} className={`wf-model-card ${store.installed ? '' : 'wf-model-missing'}`}>
            <div className="wf-model-top">
              <strong>{store.name}</strong>
              {store.installed ? <Badge tone="green">Installed{store.version ? ` ${store.version}` : ''}</Badge> : <Badge tone="slate">Not installed</Badge>}
            </div>
            <small><code>pip install {store.package}</code>{store.default ? ' · default' : ''}{store.metadata_filtering ? ' · metadata filtering' : ''}</small>
            <p>{store.summary}</p>
            <p className="wf-note">{store.notes}</p>
            <small><strong>Needs:</strong> {store.requirements}</small>
            <small><strong>Stored in:</strong> <code>documents\uploads\&lt;id&gt;\{store.storage.replaceAll('/', '\\')}</code></small>
            {result && <small className={result.ok ? 'wf-test-ok' : 'wf-test-fail'}>
              {result.ok ? <CheckCircle2 size={13} /> : <XCircle size={13} />} {result.ok ? `Test passed in ${result.ms} ms` : result.error}
            </small>}
            {log?.length > 0 && <pre className="wf-pip-log">{log.join('\n')}</pre>}
            <div className="wf-store-actions">
              {!store.installed && <Button size="sm" onClick={() => install(store)} disabled={Boolean(busy[store.key])}>
                {busy[store.key] === 'install' ? <span className="button-spinner" /> : <Download size={14} />} {busy[store.key] === 'install' ? 'Installing…' : 'Install'}
              </Button>}
              <Button size="sm" variant="secondary" onClick={() => test(store)} disabled={Boolean(busy[store.key]) || !store.installed}>
                {busy[store.key] === 'test' ? <span className="button-spinner" /> : <FlaskConical size={14} />} Test
              </Button>
            </div>
          </Card>
        })}
      </div>
      <p className="wf-note">Changing a document's store means rebuilding its index (on its <Link to="/documents" className="text-link">Configure page</Link>). Documents indexed before this page existed stay on ChromaDB. If a package was just installed and the test fails, restart the backend.</p>
    </section>}
  </>
}
