import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Message } from '../api/conversations'
export default function MessageBubble({ message }: { message: Message }) {
  return (
    <article className={`message ${message.role === 'user' ? 'user-message' : ''}`}>
      <strong>{message.role === 'user' ? 'You' : 'Research assistant'}</strong>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ img: () => null, a: ({children}) => <span>{children}</span> }}>
        {message.content}
      </ReactMarkdown>
      {message.sources?.map((source, i) => (
        <details key={i} className="source">
          <summary>{source.source ?? 'Document'} · Page {source.page ?? 'Unknown'}</summary>
          <p>{source.content}</p>
        </details>
      ))}
      <small>{message.model_mode ?? ''}{message.latency_ms != null ? ` · ${Math.round(message.latency_ms)} ms` : ''}</small>
    </article>
  )
}
