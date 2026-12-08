import { useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, errorMessage } from '../api/client'
import { useAuth } from '../context/AuthContext'
export default function AuthPage({ register = false }: { register?: boolean }) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const { login } = useAuth()
  const navigate = useNavigate()
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); if (busy) return; setBusy(true); setError('')
    try {
      if (register) { await api.post('/auth/register', { email, password }); navigate('/login', { replace: true, state: { registered: true } }) }
      else { await login({ email, password }); navigate('/', { replace: true }) }
    } catch (err) { setError(errorMessage(err)) } finally { setBusy(false) }
  }
  return <main className="auth-layout"><section className="intro"><div className="brand">SR <span>Scientific RAG</span></div><p className="eyebrow">PRIVATE RESEARCH WORKSPACE</p><h1>Research with evidence.</h1><p>Explore scientific documents with hybrid retrieval and Gemma-powered question answering.</p><div className="features"><span>Private PDF collections</span><span>FAISS + BM25 retrieval</span><span>Base and QLoRA model modes</span></div></section><section className="auth-card"><p className="eyebrow">ACCOUNT ACCESS</p><h2>{register ? 'Create your account' : 'Welcome back'}</h2><p>{register ? 'Start your private research workspace.' : 'Sign in to your research workspace.'}</p><form onSubmit={submit}><label>Email<input type="email" autoComplete="email" required maxLength={254} value={email} onChange={e => setEmail(e.target.value)} /></label><label>Password<input type="password" autoComplete={register ? 'new-password' : 'current-password'} required minLength={register ? 12 : 1} maxLength={128} value={password} onChange={e => setPassword(e.target.value)} /></label>{register && <small>Use at least 12 characters.</small>}{error && <p role="alert" className="error">{error}</p>}<button className="primary" disabled={busy}>{busy ? 'Please wait…' : register ? 'Create account' : 'Sign in'}</button></form><p>{register ? 'Already registered? ' : 'New here? '}<Link to={register ? '/login' : '/register'}>{register ? 'Sign in' : 'Create account'}</Link></p></section></main>
}
