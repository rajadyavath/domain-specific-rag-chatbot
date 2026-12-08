import { useState, useCallback } from 'react'
import type { ReactNode } from 'react'
import { api, authHeaders } from '../api/client'
import type { User, Credentials } from '../api/client'
import { Context } from './useAuth'
export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<{ user: User; token: string } | null>(null)
  const logout = useCallback(() => setSession(null), [])
  async function login(credentials: Credentials) {
    const { data } = await api.post<{ access_token: string }>('/auth/login', credentials)
    const token = data.access_token
    const { data: user } = await api.get<User>('/auth/me', { headers: authHeaders(token) })
    setSession({ user, token })
  }
  return <Context.Provider value={{ user: session?.user ?? null, token: session?.token ?? null, login, logout }}>{children}</Context.Provider>
}
