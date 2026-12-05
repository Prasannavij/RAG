import { Navigate, Route, Routes } from 'react-router-dom'
import AppLayout from './layouts/AppLayout.jsx'
import Dashboard from './pages/Dashboard/Dashboard.jsx'
import Evaluation from './pages/Evaluation/Evaluation.jsx'
import Compare from './pages/Compare/Compare.jsx'
import Monitoring from './pages/Monitoring/Monitoring.jsx'
import Documents from './pages/Documents/Documents.jsx'
import ConfigureDocument from './pages/Documents/ConfigureDocument.jsx'
import DocumentChat from './pages/Documents/DocumentChat.jsx'
import Models from './pages/Models/Models.jsx'
import VectorDbs from './pages/VectorDbs/VectorDbs.jsx'

export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<Dashboard />} />
        <Route path="documents" element={<Documents />} />
        <Route path="documents/:id/configure" element={<ConfigureDocument />} />
        <Route path="documents/:id/chat" element={<DocumentChat />} />
        <Route path="models" element={<Models />} />
        <Route path="vector-dbs" element={<VectorDbs />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="compare" element={<Compare />} />
        <Route path="monitoring" element={<Monitoring />} />
        {/* Old single-collection pages, removed: send bookmarks somewhere useful. */}
        <Route path="knowledge-base" element={<Navigate to="/documents" replace />} />
        <Route path="playground" element={<Navigate to="/documents" replace />} />
        <Route path="configuration" element={<Navigate to="/models" replace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
