export interface Source {
  index: number
  title: string
  url: string | null
  source: 'local' | 'web_search'
  chunk_id: number | string | null
  snippet: string
  score: number | null
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  text: string
  rewritten_query?: string
  item_names: string[]
  sources: Source[]
  ts?: number | string
  stage?: string
  error?: string
}

export interface Session {
  session_id: string
  title: string
  message_count: number
  created_at: number | string | null
  updated_at: number | string | null
}

export interface ImportSummary {
  item_name: string
  file_title: string
  chunk_count: number
}

export interface ImportTask {
  task_id: string
  filename: string
  status: 'queued' | 'running' | 'success' | 'failed'
  stage: string
  created_at: string
  updated_at: string
  summary: ImportSummary | null
  error: string | null
}

export interface ApiErrorBody {
  detail?: string
}
