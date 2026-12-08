import { useEffect, useState } from 'react'
import axios from 'axios'
import { errorMessage } from '../api/client'
import { research } from '../api/research'
import type { DocumentInfo, Evidence } from '../api/research'

interface Props {
  token: string; selected: number | null; modes: string[]; ready: boolean; busy: boolean
  onWorking: (value: boolean) => void; onSent: () => void; onUnauthorized: () => void
}
export default function ResearchTools({ token, selected, modes, ready, busy, onWorking, onSent, onUnauthorized }: Props) {
  const [docs, setDocs] = useState<DocumentInfo[]>([])
  const [file, setFile] = useState<File | null>(null)
  const [fileKey, setFileKey] = useState(0)
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState('base')
  const [topK, setTopK] = useState(10)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [results, setResults] = useState<Evidence[] | null>(null)
  const activeMode = modes.includes(mode) ? mode : modes[0] ?? ''
  const locked = pending || busy
  useEffect(() => {
    const controller = new AbortController()
    research(token).list(controller.signal).then(data => {
      if (!controller.signal.aborted) setDocs(data)
    }).catch(err => {
      if (controller.signal.aborted) return
      if (axios.isAxiosError(err) && err.response?.status === 401) onUnauthorized()
      else setError(errorMessage(err))
    })
    return () => controller.abort()
  }, [token, onUnauthorized])
  async function run(task: () => Promise<void>) {
    if (locked) return
    setPending(true)
    onWorking(true)
    setError('')
    setNotice('')
    try { await task() }
    catch (err) {
      if (axios.isAxiosError(err) && err.response?.status === 401) onUnauthorized()
      else setError(errorMessage(err))
    } finally { setPending(false); onWorking(false) }
  }
  const client = research(token)
  async function reload() { setDocs(await client.list()) }
  async function upload() {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.pdf') || file.size > 20 * 1024 * 1024) {
      setError('Choose a PDF no larger than 20 MB.'); return
    }
    await client.upload(file)
    setFile(null); setFileKey(v => v + 1)
    await reload()
    setNotice('PDF uploaded. Index it before searching.')
  }
  async function index(doc: DocumentInfo) {
    setResults(null)
    try { const result = await client.index(doc.id); setNotice(`Indexed ${result.chunks} chunks.`) }
    finally { await reload() }
  }
  async function download(doc: DocumentInfo) {
    const blob = await client.download(doc.id)
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url; link.download = doc.original_filename
    document.body.appendChild(link); link.click(); link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  async function remove(doc: DocumentInfo) {
    if (!window.confirm(`Delete ${doc.original_filename} and its index?`)) return
    await client.remove(doc.id); setResults(null); await reload()
  }
  const valid = question.trim().length >= 5 && question.trim().length <= 2000
  return (
    <section className="research-tools">
      {error && <p className="error" role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {pending && <p role="status">Working… please wait.</p>}
      <section className="notice">
        <h2>Private documents</h2>
        <div className="research-actions">
          <input key={fileKey} aria-label="Choose PDF" type="file" accept=".pdf,application/pdf"
            disabled={locked} onChange={e => setFile(e.target.files?.[0] ?? null)} />
          <button disabled={locked || !file} onClick={() => void run(upload)}>Upload PDF</button>
          <button disabled={locked} onClick={() => void run(reload)}>Refresh documents</button>
        </div>
        {!docs.length && <p>No documents uploaded.</p>}
        {docs.map(doc => (
          <article className="document-row" key={doc.id}>
            <strong>{doc.original_filename}</strong>
            <small>{doc.page_count} pages · {Math.ceil(doc.size_bytes / 1024)} KB · {doc.status}</small>
            <div className="research-actions">
              <button disabled={locked} onClick={() => void run(() => index(doc))}>Index / reindex</button>
              <button disabled={locked} onClick={() => void run(() => download(doc))}>Download</button>
              <button disabled={locked} onClick={() => void run(() => remove(doc))}>Delete</button>
            </div>
          </article>
        ))}
      </section>
      <section className="notice">
        <h2>Ask your documents</h2>
        <p>Search evidence independently of model generation. Questions are single-turn.</p>
        <textarea aria-label="Research question" value={question} maxLength={2000} rows={4}
          disabled={locked} onChange={e => { setQuestion(e.target.value); setResults(null) }} />
        <div className="research-actions">
          <label>Evidence count <select value={topK} disabled={locked} onChange={e => { setTopK(Number(e.target.value)); setResults(null) }}>
            {[5, 10, 20].map(n => <option key={n} value={n}>{n}</option>)}
          </select></label>
          <label>Model <select value={activeMode} disabled={locked || !modes.length} onChange={e => setMode(e.target.value)}>
            {!modes.length && <option value="">Unavailable</option>}
            {modes.map(m => <option key={m} value={m}>{m}</option>)}
          </select></label>
          <button disabled={locked || !valid} onClick={() => void run(async () => {
            setResults(null); setResults(await client.retrieve(question.trim(), topK))
          })}>Search evidence</button>
          <button className="primary" disabled={locked || !valid || !ready || selected === null || !activeMode}
            onClick={() => void run(async () => {
              if (selected === null || !activeMode) return
              const response = await client.send(selected, question.trim(), activeMode, topK)
              setQuestion(''); setResults(null)
              setNotice(`Answer saved. Verification: ${response.verification_status}`)
              onSent()
            })}>Generate answer</button>
        </div>
        {!modes.length && <p>Generation unavailable. Evidence search remains available.</p>}
        {selected === null && <p>Select a conversation to save generated answers.</p>}
        {results !== null && <div aria-live="polite">
          <h3>Retrieved evidence ({results.length}) — not generated answers</h3>
          {results.map((r, i) => <details className="source" key={i}>
            <summary>{r.source} · Page {r.page} · Reranker {r.reranker_score.toFixed(2)}</summary>
            <p>{r.content}</p>
          </details>)}
        </div>}
      </section>
    </section>
  )
}
