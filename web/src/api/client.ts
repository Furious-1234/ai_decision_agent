import type { ApiErrorBody, ChatMessage, ImportTask, Session } from '../types'

export const MAX_QUERY_LENGTH = 4000
export const MAX_UPLOAD_BYTES = Number(import.meta.env.VITE_MAX_UPLOAD_BYTES || 50 * 1024 * 1024)

async function checkedJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message = `请求失败（${response.status}）`
    try {
      const body = (await response.json()) as ApiErrorBody
      message = body.detail || message
    } catch {
      // 非 JSON 错误响应保留状态码提示。
    }
    throw new Error(message)
  }
  return (await response.json()) as T
}

export async function getSessions(): Promise<Session[]> {
  return checkedJson<Session[]>(await fetch('/api/sessions'))
}

export async function getMessages(sessionId: string): Promise<ChatMessage[]> {
  return checkedJson<ChatMessage[]>(await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`))
}

export async function deleteSession(sessionId: string): Promise<void> {
  await checkedJson<{ deleted_count: number }>(
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' }),
  )
}

export async function postChatStream(
  sessionId: string,
  query: string,
  signal: AbortSignal,
  onEvent: (event: string, data: Record<string, unknown>) => void,
): Promise<void> {
  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, query }),
    signal,
  })
  if (!response.ok) {
    let message = `请求失败（${response.status}）`
    try {
      const body = (await response.json()) as ApiErrorBody
      message = body.detail || message
    } catch {
      // 保留状态码提示。
    }
    throw new Error(message)
  }
  if (!response.body) throw new Error('后端没有返回流式响应')

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value, { stream: !done })
    let boundary = buffer.search(/\r?\n\r?\n/)
    while (boundary >= 0) {
      const rawBlock = buffer.slice(0, boundary)
      const delimiter = buffer.slice(boundary).match(/^\r?\n\r?\n/)?.[0] || '\n\n'
      buffer = buffer.slice(boundary + delimiter.length)
      parseSseBlock(rawBlock, onEvent)
      boundary = buffer.search(/\r?\n\r?\n/)
    }
    if (done) break
  }
  if (buffer.trim()) parseSseBlock(buffer, onEvent)
  reader.releaseLock()
}

function parseSseBlock(block: string, onEvent: (event: string, data: Record<string, unknown>) => void): void {
  let eventName = 'message'
  const dataLines: string[] = []
  for (const line of block.split(/\r?\n/)) {
    if (!line || line.startsWith(':')) continue
    const separator = line.indexOf(':')
    const field = separator < 0 ? line : line.slice(0, separator)
    let value = separator < 0 ? '' : line.slice(separator + 1)
    if (value.startsWith(' ')) value = value.slice(1)
    if (field === 'event') eventName = value
    if (field === 'data') dataLines.push(value)
  }
  if (!dataLines.length) return
  try {
    const parsed: unknown = JSON.parse(dataLines.join('\n'))
    if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
      onEvent(eventName, parsed as Record<string, unknown>)
    }
  } catch {
    onEvent('error', { message: '服务器返回了无法解析的事件数据' })
  }
}

export async function uploadImport(file: File): Promise<{ task_id: string; filename: string; status: string }> {
  const body = new FormData()
  body.append('file', file)
  return checkedJson(await fetch('/api/import/tasks', { method: 'POST', body }))
}

export async function getImportTasks(): Promise<ImportTask[]> {
  return checkedJson<ImportTask[]>(await fetch('/api/import/tasks'))
}

export function subscribeImport(
  taskId: string,
  onEvent: (event: string, data: Record<string, unknown>) => void,
): EventSource {
  const source = new EventSource(`/api/import/tasks/${encodeURIComponent(taskId)}/events`)
  for (const name of ['progress', 'done', 'error']) {
    source.addEventListener(name, (event: MessageEvent<string>) => {
      try {
        const data: unknown = JSON.parse(event.data)
        if (typeof data === 'object' && data !== null && !Array.isArray(data)) {
          onEvent(name, data as Record<string, unknown>)
        }
      } catch {
        onEvent('error', { message: '导入进度数据无法解析' })
      }
    })
  }
  return source
}
