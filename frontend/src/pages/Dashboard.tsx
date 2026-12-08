import { useEffect, useState } from 'react'
import axios from 'axios'
import { api, authHeaders, errorMessage } from '../api/client'
import type { InferenceHealth } from '../api/client'
import { useAuth } from '../context/AuthContext'
export default function Dashboard() {
  const { user, token, logout } = useAuth()
  const [database, setDatabase] = useState('Checking…')
  const [inference, setInference] = useState<InferenceHealth | null>(null)
  const [modes, setModes] = useState<string[]>([])
  const [error, setError] = useState('')
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    if (!token) return
    const controller = new AbortController()
    const config = { headers: authHeaders(token), signal: controller.signal }
    async function load() {
      setError(''); setDatabase('Checking…'); setInference(null); setModes([])
      try {
        const { data } = await api.get<{ database: string }>('/health', { signal: controller.signal })
        if (!controller.signal.aborted) setDatabase(data.database)
        const [health, models] = await Promise.all([api.get<InferenceHealth>('/inference/health', config), api.get<{ modes: string[] }>('/inference/models', config)])
        if (!controller.signal.aborted) { setInference(health.data); setModes(models.data.modes) }
      } catch (err) {
        if (controller.signal.aborted) return
        if (axios.isAxiosError(err) && err.response?.status === 401) { logout(); return }
        setError(errorMessage(err)); setDatabase('Not confirmed')
      }
    }
    void load(); return () => controller.abort()
  // Refresh only when the session or explicit refresh changes.
  }, [token, refresh])
  return <main className="workspace"><aside><div className="brand">SR <span>Scientific RAG</span></div><p className="eyebrow">WORKSPACE</p><div className="nav-active">Overview</div><p className="muted">Conversations and documents will be added in the next checkpoint.</p><div className="account"><small>Signed in as</small><p>{user?.email}</p><button onClick={logout}>Sign out</button></div></aside><section className="dashboard"><header><div><p className="eyebrow">RESEARCH WORKSPACE</p><h1>Workspace overview</h1></div><button onClick={() => setRefresh(v => v + 1)}>Refresh status</button></header>{error && <p role="alert" className="error">{error}</p>}<div className="status-grid"><article><p>Database</p><h2>{database}</h2><small>PostgreSQL · live API status</small></article><article><p>Inference</p><h2>{inference?.status ?? 'Not confirmed'}</h2><small>{inference?.provider ?? 'Awaiting API response'}</small></article><article><p>Available model modes</p><h2>{modes.length}</h2><small>{modes.join(', ') || 'No active model modes reported'}</small></article></div><section className="notice"><h2>Research workspace foundation</h2><p>Authentication is connected to the backend. Document management and chat controls are not implemented in this checkpoint.</p>{inference?.status === 'unavailable' && <p className="warning">Generation is unavailable until a genuine inference provider is configured.</p>}</section></section></main>
}
