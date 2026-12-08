import { useEffect, useState } from 'react'
import axios from 'axios'
import { api, authHeaders, errorMessage } from '../api/client'
import type { InferenceHealth } from '../api/client'
import { conversations } from '../api/conversations'
import type { Conversation, ConversationDetail } from '../api/conversations'
import { useAuth } from '../context/useAuth'
import ResearchTools from '../components/ResearchTools'
import MessageBubble from '../components/MessageBubble'

export default function Dashboard() {
  const { user, token, logout } = useAuth()
  const [items, setItems] = useState<Conversation[]>([])
  const [selected, setSelected] = useState<number | null>(null)
  const [detail, setDetail] = useState<ConversationDetail | null>(null)
  const [database, setDatabase] = useState('Checking…')
  const [inference, setInference] = useState<InferenceHealth | null>(null)
  const [modes, setModes] = useState<string[]>([])
  const [error, setError] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(false)
  const [working, setWorking] = useState(false)
  useEffect(() => {
    if (!token) return
    const controller = new AbortController()
    const config = { headers: authHeaders(token), signal: controller.signal }
    async function load() {
      try {
        const [db, health, models, chats] = await Promise.all([
          api.get<{ database: string }>('/health', config),
          api.get<InferenceHealth>('/inference/health', config),
          api.get<{ modes: string[] }>('/inference/models', config),
          conversations(token!).list(controller.signal),
        ])
        if (controller.signal.aborted) return
        setDatabase(db.data.database)
        setInference(health.data)
        setModes(models.data.modes)
        setItems(chats)
      } catch (err) {
        if (controller.signal.aborted) return
        if (axios.isAxiosError(err) && err.response?.status === 401) logout()
        else { setError(errorMessage(err)); setDatabase('Not confirmed'); setInference(null); setModes([]) }
      }
    }
    void load()
    return () => controller.abort()
  }, [token, refresh, logout])
  useEffect(() => {
    if (!token || selected === null) return
    const controller = new AbortController()
    conversations(token).detail(selected, controller.signal).then(data => {
      if (!controller.signal.aborted) setDetail(data)
    }).catch(err => {
      if (controller.signal.aborted) return
      if (axios.isAxiosError(err) && err.response?.status === 401) logout()
      else setError(errorMessage(err))
    }).finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [token, selected, refresh, logout])
  function selectConversation(id: number | null) {
    if (id === selected) return
    setDetail(null)
    setLoading(id !== null)
    setSelected(id)
  }

  function refreshWorkspace() {
    setError('')
    if (selected !== null) {
      setLoading(true)
      setDetail(null)
    }
    setRefresh(v => v + 1)
  }

  async function change(action: 'create' | 'rename' | 'delete') {
    if (!token || busy) return
    const id = selected
    if (action !== 'create' && id === null) return
    const title = action === 'delete' ? null : window.prompt('Conversation title', action === 'create' ? 'New research conversation' : detail?.title ?? '')
    if (action !== 'delete' && (!title?.trim() || title.trim().length > 200)) return
    if (action === 'delete' && !window.confirm('Delete this conversation and its messages?')) return
    setBusy(true)
    setError('')
    try {
      const client = conversations(token)
      if (action === 'create') {
        const chat = await client.create(title!.trim())
        selectConversation(chat.id)
      } else if (action === 'rename') await client.rename(id!, title!.trim())
      else { await client.remove(id!); selectConversation(null) }
      if (action === 'rename') { setLoading(true); setDetail(null) }
      setRefresh(v => v + 1)
    } catch (err) {
      if (axios.isAxiosError(err) && err.response?.status === 401) logout()
      else setError(errorMessage(err))
    } finally { setBusy(false) }
  }
  return (
    <main className="workspace">
      <aside>
        <div className="brand">SR <span>Scientific RAG</span></div>
        <button className="primary" disabled={busy || working} onClick={() => void change('create')}>+ New conversation</button>
        <button disabled={busy || working} onClick={() => selectConversation(null)}>Workspace overview</button>
        <p className="eyebrow">CHAT HISTORY</p>
        <nav className="chat-list" aria-label="Conversations">
          {items.length === 0 && <small>No conversations yet.</small>}
          {items.map(chat => (
            <button key={chat.id} disabled={busy || working} aria-current={selected === chat.id ? 'page' : undefined}
              className={selected === chat.id ? 'nav-active' : ''} onClick={() => selectConversation(chat.id)}>
              {chat.title}
            </button>
          ))}
        </nav>
        <div className="account"><small>Signed in as</small><p>{user?.email}</p><button onClick={logout}>Sign out</button></div>
      </aside>
      <section className="dashboard">
        <header>
          <div><p className="eyebrow">RESEARCH WORKSPACE</p><h1>{selected === null ? 'Workspace overview' : detail?.title ?? 'Conversation'}</h1></div>
          <div className="chat-actions">
            {selected !== null && <><button disabled={busy || working || !detail} onClick={() => void change('rename')}>Rename</button><button disabled={busy || working || !detail} onClick={() => void change('delete')}>Delete</button></>}
            <button disabled={busy || working} onClick={refreshWorkspace}>Refresh</button>
          </div>
        </header>
        {error && <p role="alert" className="error">{error}</p>}
        {selected === null ? (
          <>
            <div className="status-grid">
              <article><p>Database</p><h2>{database}</h2><small>PostgreSQL · live API status</small></article>
              <article><p>Inference</p><h2>{inference?.status ?? 'Not confirmed'}</h2><small>{inference?.provider ?? 'Awaiting API response'}</small></article>
              <article><p>Available model modes</p><h2>{modes.length}</h2><small>{modes.join(', ') || 'No active model modes reported'}</small></article>
            </div>
            <section className="notice"><h2>Start your research</h2><p>Create or select a conversation to view your saved history.</p></section>
          </>
        ) : (
          <section className="history" aria-live="polite">
            {loading ? <p>Loading history…</p> : detail?.id === selected ? (
              detail.messages.length ? detail.messages.map(message => <MessageBubble key={message.id} message={message} />) : <p>No messages yet.</p>
            ) : <p>History not loaded.</p>}
          </section>
        )}
        {token && <ResearchTools token={token} selected={selected} modes={modes}
          ready={!loading && detail?.id === selected} busy={busy} onWorking={setWorking}
          onSent={refreshWorkspace} onUnauthorized={logout} />}

      </section>
    </main>
  )
}
