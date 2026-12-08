import { createContext, useContext, useState } from 'react'
import type { ReactNode } from 'react'
import { api, authHeaders } from '../api/client'
import type { User, Credentials } from '../api/client'
interface Auth { user: User | null; token: string | null; login: (credentials: Credentials) => Promise<void>; logout: () => void }
const Context = createContext<Auth | null>(null)
export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<{ user: User; token: string } | null>(null)
  async function login(credentials: Credentials) {
    const { data } = await api.post<{ access_token: string }>('/auth/login', credentials)
    const token = data.access_token
    const { data: user } = await api.get<User>('/auth/me', { headers: authHeaders(token) })
    setSession({ user, token })
  }
  return <Context.Provider value={{ user: session?.user ?? null, token: session?.token ?? null, login, logout: () => setSession(null) }}>{children}</Context.Provider>
}
export function useAuth() { const value = useContext(Context); if (!value) throw new Error('AuthProvider missing'); return value }
