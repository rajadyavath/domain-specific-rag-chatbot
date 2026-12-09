import { api, authHeaders } from './client'
export interface Conversation { id: number; title: string; created_at: string }
export interface Source { source?: string; page?: number; content?: string }
export interface Message {
  id: number; role: string; content: string; model_mode: string | null;
  sources: Source[] | null; latency_ms: number | null; created_at: string
}
export interface ConversationDetail extends Conversation { messages: Message[] }
export const conversations = (token: string) => {
  const config = { headers: authHeaders(token) }
  return {
    list: async (signal?: AbortSignal) => (await api.get<Conversation[]>('/conversations', { ...config, signal })).data,
    detail: async (id: number, signal?: AbortSignal) => (await api.get<ConversationDetail>(`/conversations/${id}`, { ...config, signal })).data,
    create: async (title: string) => (await api.post<Conversation>('/conversations', { title }, config)).data,
    rename: async (id: number, title: string) => (await api.patch<Conversation>(`/conversations/${id}`, { title }, config)).data,
    remove: async (id: number) => { await api.delete(`/conversations/${id}`, config) },
  }
}
