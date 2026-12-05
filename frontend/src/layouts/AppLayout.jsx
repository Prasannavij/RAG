import { useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import {
  Activity, Bell, Boxes, Columns2, Command, Cpu, Database, FileUp, FlaskConical,
  LayoutDashboard, Menu, Search, Sparkles, X,
} from 'lucide-react'
import { getHealth } from '../api.js'
import { Toast } from '../components/ui.jsx'
import { APP_NAME, BRAND } from '../brand.js'

const navigation = [
  { label: 'Overview', items: [{ label: 'Dashboard', path: '/', icon: LayoutDashboard }] },
  { label: 'Document chat', items: [
    { label: 'Documents', path: '/documents', icon: FileUp },
    { label: 'Models', path: '/models', icon: Cpu },
    { label: 'Vector DBs', path: '/vector-dbs', icon: Database },
  ] },
  { label: 'Insights', items: [
    { label: 'Evaluation', path: '/evaluation', icon: FlaskConical },
    { label: 'Compare', path: '/compare', icon: Columns2 },
    { label: 'Monitoring', path: '/monitoring', icon: Activity },
  ] },
]

const pageNames = {
  '/': 'Dashboard', '/evaluation': 'Evaluation', '/compare': 'Compare', '/monitoring': 'Monitoring',
  '/documents': 'Documents', '/models': 'Models', '/vector-dbs': 'Vector DBs',
}
const pageName = (path) => pageNames[path]
  || (path.endsWith('/configure') ? 'Configure document' : path.endsWith('/chat') ? 'Document chat' : 'Dashboard')

export default function AppLayout() {
  const location = useLocation()
  useEffect(() => { document.title = `${pageName(location.pathname)} · ${APP_NAME}` }, [location.pathname])
  const navigate = useNavigate()
  const searchRef = useRef(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [toast, setToast] = useState(null)
  const [health, setHealth] = useState(null)
  const notify = (message, type = 'success') => {
    const id = Date.now()
    setToast({ message, type, id })
    window.setTimeout(() => setToast((current) => current?.id === id ? null : current), 3800)
  }
  useEffect(() => {
    const focusSearch = (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        searchRef.current?.focus()
      }
    }
    window.addEventListener('keydown', focusSearch)
    return () => window.removeEventListener('keydown', focusSearch)
  }, [])
  useEffect(() => {
    let active = true
    getHealth().then((result) => {
      if (active) setHealth(result)
    }).catch(() => {
      if (active) setHealth({ status: 'unavailable' })
    })
    return () => { active = false }
  }, [])
  const searchPage = (event) => {
    if (event.key !== 'Enter') return
    const query = event.currentTarget.value.trim().toLowerCase()
    const match = query && navigation.flatMap((group) => group.items).find((item) =>
      item.label.toLowerCase().includes(query) || item.path.includes(query),
    )
    if (match) {
      navigate(match.path)
      event.currentTarget.value = ''
    } else if (query) {
      notify(`No page matches “${event.currentTarget.value.trim()}”.`, 'info')
    }
  }

  return (
    <div className="app-shell">
      {sidebarOpen && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><Command size={19} strokeWidth={2.2} /></div>
          <div className="brand-name">{BRAND.first}<span>{BRAND.second}</span><small>{BRAND.tagline.toUpperCase()}</small></div>
          <button type="button" className="mobile-close icon-button" aria-label="Close navigation" onClick={() => setSidebarOpen(false)}><X size={17} /></button>
        </div>
        <div className="workspace-switch">
          <span className="workspace-avatar"><Boxes size={16} /></span>
          <span className="workspace-copy"><strong>Local RAG workspace</strong><small>Single backend instance</small></span>
        </div>
        <nav className="side-nav" aria-label="Main navigation">
          {navigation.map((group) => (
            <div className="nav-group" key={group.label}>
              <div className="nav-group-label">{group.label}</div>
              {group.items.map(({ label, path, icon: Icon }) => (
                <NavLink key={path} to={path} end={path === '/'} onClick={() => setSidebarOpen(false)} className={({ isActive }) => `nav-link ${isActive ? 'nav-active' : ''}`}>
                  <Icon size={17} strokeWidth={1.8} /><span>{label}</span>
                </NavLink>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="plan-card">
            <div className="plan-icon"><Sparkles size={16} /></div>
            <strong>Backend connection</strong>
            <span>{health?.status === 'ok' ? `Connected · ${health.ready ?? 0} of ${health.documents ?? 0} documents ready` : health?.status === 'unavailable' ? 'API unavailable' : 'Checking API…'}</span>
            <button type="button" onClick={() => navigate('/models')}>View installed models <span>→</span></button>
          </div>
          <div className="profile-button">
            <span className="profile-avatar">R</span>
            <span className="profile-copy"><strong>RAG instance</strong><small>Local workspace</small></span>
          </div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu icon-button" aria-label="Open navigation" onClick={() => setSidebarOpen(true)}><Menu size={19} /></button>
            <span className="topbar-context">Workspace</span><span className="topbar-slash">/</span>
            <strong>{pageName(location.pathname)}</strong>
          </div>
          <div className="topbar-right">
            <label className="global-search"><Search size={15} /><input ref={searchRef} onKeyDown={searchPage} placeholder="Search pages..." aria-label="Search pages" /><kbd>⌘ K</kbd></label>
            <button type="button" className="icon-button notification-button" aria-label="Notifications unavailable" title="Notifications are not provided by the backend" onClick={() => notify('Notifications are not provided by this backend.', 'info')}><Bell size={17} /></button>
            <span className="topbar-divider" />
            <span className={`status-live ${health?.status === 'unavailable' ? 'status-offline' : ''}`}><i /> {health?.status === 'ok' ? 'API connected' : health?.status === 'unavailable' ? 'API unavailable' : 'Checking API'}</span>
          </div>
        </header>
        <main className="main-content"><Outlet context={{ notify }} /></main>
      </div>
      {toast && <Toast key={toast.id} message={toast.message} type={toast.type} onClose={() => setToast(null)} />}
    </div>
  )
}
