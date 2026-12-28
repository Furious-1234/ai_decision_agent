<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { getImportTasks, MAX_UPLOAD_BYTES, subscribeImport, uploadImport } from '../api/client'
import type { ImportSummary, ImportTask } from '../types'

const STAGES = [
  '校验文件',
  'PDF 转 Markdown',
  '图片处理',
  '文档切片',
  '商品名识别',
  '向量化',
  '写入向量库',
]
const fileInput = ref<HTMLInputElement | null>(null)
const selectedFile = ref<File | null>(null)
const dragging = ref(false)
const uploading = ref(false)
const tasks = ref<ImportTask[]>([])
const currentTask = ref<ImportTask | null>(null)
const stageStates = ref<Record<string, 'waiting' | 'running' | 'done' | 'failed'>>({})
let eventSource: EventSource | null = null

const selectedSize = computed(() => selectedFile.value ? formatBytes(selectedFile.value.size) : '')

function formatBytes(size: number): string {
  return size < 1024 * 1024 ? `${(size / 1024).toFixed(1)} KB` : `${(size / 1024 / 1024).toFixed(2)} MB`
}

function chooseFile(): void {
  if (!uploading.value) fileInput.value?.click()
}

function acceptFile(file?: File): void {
  if (!file) return
  const suffix = file.name.toLowerCase().split('.').pop()
  if (suffix !== 'pdf' && suffix !== 'md') {
    ElMessage.error('只支持 PDF 和 Markdown 文件')
    return
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    ElMessage.error(`文件不能超过 ${formatBytes(MAX_UPLOAD_BYTES)}`)
    return
  }
  selectedFile.value = file
}

function onDrop(event: DragEvent): void {
  dragging.value = false
  acceptFile(event.dataTransfer?.files[0])
}

async function loadTasks(): Promise<void> {
  try {
    tasks.value = await getImportTasks()
  } catch (error) {
    ElMessage.error(error instanceof Error ? error.message : '任务列表加载失败')
  }
}

async function startImport(): Promise<void> {
  if (!selectedFile.value || uploading.value) return
  uploading.value = true
  closeEvents()
  try {
    const created = await uploadImport(selectedFile.value)
    currentTask.value = {
      task_id: created.task_id,
      filename: created.filename,
      status: 'queued',
      stage: '排队中',
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      summary: null,
      error: null,
    }
    stageStates.value = Object.fromEntries(STAGES.map((stage) => [stage, 'waiting']))
    selectedFile.value = null
    if (fileInput.value) fileInput.value.value = ''
    watchTask(created.task_id)
    await loadTasks()
  } catch (error) {
    ElMessage.error(error instanceof Error ? error.message : '上传失败')
  } finally {
    uploading.value = false
  }
}

function watchTask(taskId: string): void {
  closeEvents()
  eventSource = subscribeImport(taskId, (event, data) => {
    if (!currentTask.value || currentTask.value.task_id !== taskId) return
    if (event === 'progress') {
      const stage = typeof data.stage === 'string' ? data.stage : ''
      const status = typeof data.status === 'string' ? data.status : 'running'
      currentTask.value.stage = stage
      currentTask.value.status = 'running'
      if (status === 'failed') {
        stageStates.value[stage] = 'failed'
      } else if (status === 'done') {
        for (const item of STAGES) stageStates.value[item] = 'done'
      } else if (STAGES.includes(stage)) {
        const stageIndex = STAGES.indexOf(stage)
        for (const previous of STAGES.slice(0, stageIndex)) stageStates.value[previous] = 'done'
        stageStates.value[stage] = 'running'
      }
    } else if (event === 'done') {
      const summary: ImportSummary = {
        item_name: typeof data.item_name === 'string' ? data.item_name : '',
        file_title: typeof data.file_title === 'string' ? data.file_title : '',
        chunk_count: typeof data.chunk_count === 'number' ? data.chunk_count : 0,
      }
      currentTask.value.status = 'success'
      currentTask.value.stage = '完成'
      currentTask.value.summary = summary
      for (const stage of STAGES) stageStates.value[stage] = 'done'
      closeEvents()
      void loadTasks()
    } else if (event === 'error') {
      currentTask.value.status = 'failed'
      currentTask.value.error = typeof data.message === 'string' ? data.message : '导入失败'
      currentTask.value.stage = typeof data.node === 'string' ? data.node : currentTask.value.stage
      closeEvents()
      ElMessage.error(currentTask.value.error)
      void loadTasks()
    }
  })
}

function closeEvents(): void {
  eventSource?.close()
  eventSource = null
}

function statusLabel(status: ImportTask['status']): string {
  return { queued: '排队中', running: '处理中', success: '已完成', failed: '失败' }[status]
}

function formatTaskDate(value: string): string {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString()
}

onMounted(async () => {
  await loadTasks()
  const unfinished = tasks.value.find((task) => task.status === 'running' || task.status === 'queued')
  if (unfinished) {
    currentTask.value = unfinished
    stageStates.value = Object.fromEntries(STAGES.map((stage) => [stage, 'waiting']))
    watchTask(unfinished.task_id)
  }
})
onUnmounted(closeEvents)
</script>

<template>
  <section>
    <header class="page-heading">
      <div><h1>知识导入</h1><p>上传产品资料，处理后写入企业知识库</p></div>
      <el-tag size="small" effect="plain">支持 PDF / Markdown</el-tag>
    </header>
    <div class="page-content">
      <section class="upload-card">
        <div
          class="upload-drop"
          :class="{ dragging }"
          @click="chooseFile"
          @dragover.prevent="dragging = true"
          @dragleave.prevent="dragging = false"
          @drop.prevent="onDrop"
        >
          <div>
            <div class="upload-icon">⇧</div>
            <h2>拖拽文件到此处，或点击选择</h2>
            <p>支持 .pdf、.md，单个文件最大 {{ formatBytes(MAX_UPLOAD_BYTES) }}</p>
          </div>
        </div>
        <input ref="fileInput" type="file" accept=".pdf,.md,application/pdf,text/markdown,text/plain" hidden @change="acceptFile(($event.target as HTMLInputElement).files?.[0])" />
        <div v-if="selectedFile" class="picked-file">
          <span>▤</span><strong>{{ selectedFile.name }}</strong><span class="size">{{ selectedSize }}</span>
          <el-button text type="danger" :disabled="uploading" @click="selectedFile = null">移除</el-button>
        </div>
        <div class="upload-actions">
          <el-button type="primary" :loading="uploading" :disabled="!selectedFile || uploading" @click="startImport">上传并开始导入</el-button>
          <span class="upload-hint">每次处理一个任务，其余任务会排队。</span>
        </div>
        <div v-if="currentTask" class="task-result">
          <div><strong>{{ currentTask.filename }}</strong><span> · {{ statusLabel(currentTask.status) }} · {{ currentTask.stage }}</span></div>
          <div v-if="currentTask.status === 'running' || currentTask.status === 'queued'" class="stage-list">
            <div v-for="stage in STAGES" :key="stage" class="stage-item" :class="stageStates[stage]">
              <span class="stage-dot"></span>{{ stage }}
            </div>
          </div>
          <div v-if="currentTask.summary" class="task-result">
            <div><strong>商品名称：</strong>{{ currentTask.summary.item_name || '未识别' }}</div>
            <div><strong>文件标题：</strong>{{ currentTask.summary.file_title }}</div>
            <div><strong>切片数量：</strong>{{ currentTask.summary.chunk_count }}</div>
          </div>
          <el-alert v-if="currentTask.error" :title="currentTask.error" type="error" :closable="false" show-icon class="task-result" />
        </div>
      </section>

      <section class="tasks-section task-card">
        <div class="tasks-head"><h2>导入任务</h2><el-button text :loading="uploading" @click="loadTasks">刷新</el-button></div>
        <el-empty v-if="tasks.length === 0" description="还没有导入任务" :image-size="65" />
        <div v-else class="table-scroll">
          <table class="tasks-table">
            <thead><tr><th>文件</th><th>状态</th><th>当前阶段</th><th>创建时间</th><th>结果</th></tr></thead>
            <tbody>
              <tr v-for="task in tasks" :key="task.task_id">
                <td><div class="task-file" :title="task.filename">{{ task.filename }}</div></td>
                <td><span class="status-pill" :class="task.status">{{ statusLabel(task.status) }}</span></td>
                <td>{{ task.stage }}</td>
                <td>{{ formatTaskDate(task.created_at) }}</td>
                <td>{{ task.summary ? `${task.summary.item_name} · ${task.summary.chunk_count} 段` : task.error || '—' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  </section>
</template>
