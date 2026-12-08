import { api, authHeaders } from './client'
import type { Message, Source } from './conversations'
export interface DocumentInfo {
  id: number; original_filename: string; size_bytes: number; page_count: number; status: string
}
export interface Evidence extends Source { document_id: number; reranker_score: number; rrf_score: number }
export function research(token: string) {
  const config = { headers: authHeaders(token), timeout: 300000 }
  return {
    list: async (signal?: AbortSignal) => (await api.get<DocumentInfo[]>('/documents', { ...config, signal })).data,
    upload: async (file: File) => {
      const form = new FormData()
      form.append('file', file)
      return (await api.post<DocumentInfo>('/documents', form, config)).data
    },
    index: async (id: number) => (await api.post<{ chunks: number }>(`/documents/${id}/index`, null, config)).data,
    remove: async (id: number) => { await api.delete(`/documents/${id}`, config) },
    download: async (id: number) => (await api.get<Blob>(`/documents/${id}/download`, { ...config, responseType: 'blob' })).data,
    retrieve: async (question: string, top_k: number) => (await api.post<{ results: Evidence[] }>('/retrieve', { question, top_k }, config)).data.results,
    send: async (id: number, question: string, mode: string, top_k: number) =>
      (await api.post<{ user_message: Message; assistant_message: Message; verification_status: string }>(`/conversations/${id}/messages`, { question, mode, top_k }, config)).data,
  }
}
