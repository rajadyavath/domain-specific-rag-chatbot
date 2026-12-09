import axios from 'axios'
export interface User { id: number; email: string; created_at: string }
export interface Credentials { email: string; password: string }
export interface InferenceHealth { status: string; provider: string }
export const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:8004', timeout: 15000 })
export const authHeaders = (token: string) => ({ Authorization: `Bearer ${token}` })
export function errorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (error.response?.status === 422) return 'Please check the submitted fields.'
    if (!error.response) return 'Cannot reach the API. Check that FastAPI is running.'
    return `Request failed (HTTP ${error.response.status}).`
  }
  return 'An unexpected error occurred.'
}
