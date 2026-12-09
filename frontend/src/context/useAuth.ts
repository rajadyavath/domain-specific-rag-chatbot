import { createContext, useContext } from 'react'
import type { User, Credentials } from '../api/client'
interface Auth { user: User | null; token: string | null; login: (credentials: Credentials) => Promise<void>; logout: () => void }
export const Context = createContext<Auth | null>(null)
export function useAuth() { const value = useContext(Context); if (!value) throw new Error('AuthProvider missing'); return value }
