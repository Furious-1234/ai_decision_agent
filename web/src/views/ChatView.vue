<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from 'vue'
import MarkdownIt, { type StateCore, type Token } from 'markdown-it'
import DOMPurify from 'dompurify'
import hljs from 'highlight.js'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  deleteSession,
  getMessages,
  getSessions,
  MAX_QUERY_LENGTH,
  postChatStream,
} from '../api/client'
import type { ChatMessage, Session, Source } from '../types'

const sessions = ref<Session[]>([])
const messages = ref<ChatMessage[]>([])
const activeSessionId = ref('')
const question = ref('')
const loadingSessions = ref(false)
const loadingHistory = ref(false)
const sending = ref(false)
const currentStage = ref('')
const conversationEl = ref<HTMLElement | null>(null)
let abortController: AbortController | null = null
let finishedStream = false

const canSend = computed(() => question.value.trim().length > 0 && !sending.value)

function createMessage(role: ChatMessage['role'], text: string): ChatMessage {
  return {
    id: `m-${crypto.randomUUID()}`,
    role,
    text,
    item_names: [],
    sources: [],
  }
}

async function refreshSessions(): Promise<void> {
  try {
    loadingSessions.value = true
    sessions.value = await getSessions()
  } catch (error) {
    ElMessage.error(error instanceof Error ? error.message : '会话列表加载失败')
  } finally {
    loadingSessions.value = false
  }
}

async function openSession(sessionId: string): Promise<void> {
  if (sending.value || !sessionId) return
  activeSessionId.value = sessionId
  localStorage.setItem('current_session_id', sessionId)
  loadingHistory.value = true
  try {
    const history = await getMessages(sessionId)
    messages.value = history.map((message) => ({
      ...message,
      id: `m-${message.id}`,
      item_names: message.item_names || [],
      sources: message.sources || [],
    }))
    await scrollToBottom()
  } catch (error) {
    ElMessage.error(error instanceof Error ? error.message : '消息记录加载失败')
  } finally {
    loadingHistory.value = false
  }
}

function newSession(): void {
  if (sending.value) return
  const sessionId = crypto.randomUUID()
  activeSessionId.value = sessionId
  localStorage.setItem('current_session_id', sessionId)
  messages.value = []
  currentStage.value = ''
}

async function removeSession(session: Session): Promise<void> {
  try {
    await ElMessageBox.confirm(`删除“${session.title}”及其全部消息？`, '删除会话', {
      confirmButtonText: '删除',
      cancelButtonText: '取消',
      type: 'warning',
    })
    await deleteSession(session.session_id)
    sessions.value = sessions.value.filter((item) => item.session_id !== session.session_id)
    if (activeSessionId.value === session.session_id) newSession()
    ElMessage.success('会话已删除')
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      ElMessage.error(error instanceof Error ? error.message : '删除失败')
    }
  }
}

async function sendMessage(suggested?: string): Promise<void> {
  if (sending.value) return
  const query = (suggested ?? question.value).trim()
  if (!query) {
    ElMessage.warning('请输入问题')
    return
  }
  if (query.length > MAX_QUERY_LENGTH) {
    ElMessage.warning(`问题不能超过 ${MAX_QUERY_LENGTH} 个字符`)
    return
  }
  if (!activeSessionId.value) {
    activeSessionId.value = crypto.randomUUID()
    localStorage.setItem('current_session_id', activeSessionId.value)
  }

  const userMessage = createMessage('user', query)
  const assistantMessage = createMessage('assistant', '')
  messages.value.push(userMessage, assistantMessage)
  question.value = ''
  sending.value = true
  finishedStream = false
  currentStage.value = '正在连接问答服务'
  const controller = new AbortController()
  abortController = controller
  await scrollToBottom()

  try {
    await postChatStream(activeSessionId.value, query, controller.signal, (event, data) => {
      if (event === 'session' && typeof data.session_id === 'string') {
        activeSessionId.value = data.session_id
        localStorage.setItem('current_session_id', data.session_id)
      } else if (event === 'status') {
        currentStage.value = typeof data.label === 'string' ? data.label : '正在处理'
        assistantMessage.stage = currentStage.value
      } else if (event === 'token') {
        if (typeof data.content === 'string') assistantMessage.text += data.content
        void scrollToBottom()
      } else if (event === 'sources') {
        assistantMessage.sources = toSources(data.sources)
      } else if (event === 'done') {
        finishedStream = true
        assistantMessage.text = typeof data.answer === 'string' ? data.answer : assistantMessage.text
        assistantMessage.sources = toSources(data.sources)
        assistantMessage.item_names = toStrings(data.item_names)
        assistantMessage.stage = undefined
        currentStage.value = ''
        void refreshSessions()
        void scrollToBottom()
      } else if (event === 'error') {
        assistantMessage.error = typeof data.message === 'string' ? data.message : '问答请求失败'
        assistantMessage.stage = undefined
        currentStage.value = ''
        ElMessage.error(assistantMessage.error)
      }
    })
    if (!finishedStream && !controller.signal.aborted && !assistantMessage.error) {
      assistantMessage.error = '连接已中断，请重试。'
      ElMessage.error(assistantMessage.error)
    }
  } catch (error) {
    if (controller.signal.aborted) {
      assistantMessage.stage = undefined
      currentStage.value = ''
      if (!assistantMessage.text) assistantMessage.text = '已停止生成。'
    } else {
      assistantMessage.error = error instanceof Error ? error.message : '问答请求失败'
      assistantMessage.stage = undefined
      currentStage.value = ''
      ElMessage.error(assistantMessage.error)
    }
  } finally {
    sending.value = false
    abortController = null
    await refreshSessions()
    await scrollToBottom()
  }
}

function stopGeneration(): void {
  abortController?.abort()
}

function toSources(value: unknown): Source[] {
  if (!Array.isArray(value)) return []
  return value.filter((item): item is Source => {
    if (typeof item !== 'object' || item === null) return false
    const source = item as Partial<Source>
    return typeof source.index === 'number' && typeof source.title === 'string'
  })
}

function toStrings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
}

function renderMarkdown(text: string, messageId: string): string {
  function escapeHtml(value: string): string {
    return value.replace(/[&<>"']/g, (character) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[character] || character)
  }
  const markdown = new MarkdownIt({
    html: false,
    linkify: true,
    breaks: true,
    highlight(code, language) {
      if (language && hljs.getLanguage(language)) {
        return `<pre class="hljs"><code>${hljs.highlight(code, { language }).value}</code></pre>`
      }
      return `<pre class="hljs"><code>${escapeHtml(code)}</code></pre>`
    },
  })
  const defaultLinkOpen = markdown.renderer.rules.link_open
  markdown.renderer.rules.link_open = (tokens, index, options, env, self) => {
    tokens[index].attrSet('target', '_blank')
    tokens[index].attrSet('rel', 'noopener noreferrer')
    return defaultLinkOpen
      ? defaultLinkOpen(tokens, index, options, env, self)
      : self.renderToken(tokens, index, options)
  }
  markdown.core.ruler.after('inline', 'citation_links', (state: StateCore) => {
    const cloneToken = (original: Token, type: string, content: string): Token => {
      return Object.assign(
        Object.create(Object.getPrototypeOf(original)) as Token,
        original,
        { type, content },
      )
    }
    for (const token of state.tokens) {
      if (token.type !== 'inline' || !token.children) continue
      const rewritten: Token[] = []
      for (const child of token.children) {
        if (child.type !== 'text') {
          rewritten.push(child)
          continue
        }
        const pattern = /\[(\d+)\]/g
        let lastIndex = 0
        let match = pattern.exec(child.content)
        while (match) {
          if (match.index > lastIndex) {
            rewritten.push(cloneToken(child, 'text', child.content.slice(lastIndex, match.index)))
          }
          rewritten.push(cloneToken(
            child,
            'html_inline',
            `<a class="citation-link" href="#source-${messageId}-${match[1]}">[${match[1]}]</a>`,
          ))
          lastIndex = match.index + match[0].length
          match = pattern.exec(child.content)
        }
        if (lastIndex < child.content.length || lastIndex === 0) {
          rewritten.push(cloneToken(child, 'text', child.content.slice(lastIndex)))
        }
      }
      token.children = rewritten
    }
  })
  return DOMPurify.sanitize(markdown.render(text), { USE_PROFILES: { html: true } })
}

async function scrollToBottom(): Promise<void> {
  await nextTick()
  const container = conversationEl.value
  if (container) container.scrollTop = container.scrollHeight
}

function jumpToSource(messageId: string, index: number): void {
  const target = document.getElementById(`source-${messageId}-${index}`)
  target?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  target?.classList.add('highlighted')
  window.setTimeout(() => target?.classList.remove('highlighted'), 1500)
}

function handleAnswerClick(event: MouseEvent): void {
  const target = event.target
  if (!(target instanceof HTMLElement)) return
  const citation = target.closest<HTMLAnchorElement>('a.citation-link')
  if (!citation) return
  event.preventDefault()
  const id = citation.hash.slice(1)
  const source = document.getElementById(id)
  source?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  source?.classList.add('highlighted')
  window.setTimeout(() => source?.classList.remove('highlighted'), 1500)
}

function formatDate(value: number | string | null): string {
  if (value === null) return ''
  const date = typeof value === 'number' ? new Date(value * 1000) : new Date(value)
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString()
}

onMounted(async () => {
  loadingSessions.value = true
  try {
    sessions.value = await getSessions()
    const lastSession = localStorage.getItem('current_session_id')
    if (lastSession && sessions.value.some((item) => item.session_id === lastSession)) {
      await openSession(lastSession)
    }
  } catch (error) {
    ElMessage.error(error instanceof Error ? error.message : '会话列表加载失败')
  } finally {
    loadingSessions.value = false
  }
})
</script>

<template>
  <section class="chat-layout">
    <header class="page-heading">
      <div><h1>产品问答</h1><p>基于企业产品资料与网络信息为你解答</p></div>
      <el-tag size="small" effect="plain" type="success">知识库在线</el-tag>
    </header>
    <div class="chat-body">
      <aside class="session-pane">
        <el-button class="new-chat" type="primary" plain @click="newSession">＋ 新建对话</el-button>
        <div class="session-heading">最近会话</div>
        <div v-loading="loadingSessions" class="session-list">
          <div v-for="session in sessions" :key="session.session_id" class="session-row" :class="{ active: activeSessionId === session.session_id }">
            <button class="session-select" :class="{ active: activeSessionId === session.session_id }" :title="session.title" @click="openSession(session.session_id)">
              <span>{{ session.title || '新对话' }}</span>
              <small v-if="session.updated_at">{{ formatDate(session.updated_at) }}</small>
            </button>
            <button class="session-delete" aria-label="删除会话" @click="removeSession(session)">×</button>
          </div>
          <el-empty v-if="!loadingSessions && sessions.length === 0" description="还没有历史会话" :image-size="55" />
        </div>
      </aside>
      <main class="chat-main">
        <div ref="conversationEl" class="conversation">
          <div v-if="messages.length === 0" class="empty-state">
            <div class="welcome-icon">✦</div>
            <h2>有什么产品问题想了解？</h2>
            <p>可以询问产品规格、使用方法或安全注意事项</p>
            <div class="suggestions">
              <button class="suggestion" @click="sendMessage('HAK180 支持哪些纸张类型？')">HAK180 支持哪些纸张类型？</button>
              <button class="suggestion" @click="sendMessage('使用产品时有哪些安全注意事项？')">使用产品时有哪些安全注意事项？</button>
              <button class="suggestion" @click="sendMessage('帮我查询产品的主要规格')">帮我查询产品的主要规格</button>
            </div>
          </div>
          <div v-for="message in messages" :key="message.id" class="message-row" :class="message.role">
            <div class="avatar">{{ message.role === 'assistant' ? 'AI' : '我' }}</div>
            <div class="message-content">
              <div v-if="message.stage" class="message-stage"><span class="stage-dot"></span>{{ message.stage }}</div>
              <div v-if="message.role === 'assistant' && !message.text && !message.stage && sending" class="message-stage">正在准备回答…</div>
              <div class="message-bubble" @click="handleAnswerClick">
                <div v-if="message.role === 'assistant'" class="assistant-answer" v-html="renderMarkdown(message.text, message.id)"></div>
                <span v-else>{{ message.text }}</span>
              </div>
              <div v-if="message.error" class="message-error">{{ message.error }}</div>
              <div v-if="message.role === 'assistant' && message.sources.length" class="sources">
                <div class="sources-title">参考资料 · {{ message.sources.length }}</div>
                <div v-for="source in message.sources" :id="`source-${message.id}-${source.index}`" :key="source.index" class="source-card">
                  <div class="source-heading">
                    <button class="source-index" @click="jumpToSource(message.id, source.index)">{{ source.index }}</button>
                    <a v-if="source.url" class="source-link" :href="source.url" target="_blank" rel="noopener noreferrer">{{ source.title }}</a>
                    <span v-else>{{ source.title }}</span>
                    <span class="source-kind">{{ source.source === 'local' ? '本地知识库' : '网络搜索' }}</span>
                  </div>
                  <p class="source-snippet">{{ source.snippet }}</p>
                </div>
              </div>
            </div>
          </div>
        </div>
        <div class="composer-wrap">
          <div class="composer">
            <textarea v-model="question" :disabled="sending" :maxlength="MAX_QUERY_LENGTH" placeholder="输入产品问题，按 Enter 发送，Shift + Enter 换行" @keydown.enter.exact.prevent="sendMessage()"></textarea>
            <div class="composer-footer">
              <span>{{ question.length }} / {{ MAX_QUERY_LENGTH }}</span>
              <div class="send-actions">
                <el-button v-if="sending" size="small" @click="stopGeneration">停止生成</el-button>
                <el-button v-else type="primary" size="small" :disabled="!canSend" @click="sendMessage()">发送 ↑</el-button>
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  </section>
</template>
