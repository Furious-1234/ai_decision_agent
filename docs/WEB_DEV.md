# Web 问答与知识导入

## 环境要求

- Windows 项目环境，Python 3.12（使用仓库现有 `.venv`）
- Node.js 20 或更新版本、npm
- MongoDB、Milvus，以及项目配置的 LLM / Embedding 服务
- 导入 PDF 需要现有 MinerU 运行环境；文档含内嵌 Base64 图片时还需要 MinIO 和视觉模型

## 后端启动

在项目根目录运行 `run_web.py`，可以同时启动后端和前端：

```powershell
.\.venv\Scripts\python.exe .\run_web.py
```

第一次启动时若 `web/node_modules` 不存在，脚本会先执行 `npm install`。按 `Ctrl+C` 会停止两个服务。脚本启动的后端不启用自动重载；修改后端代码后重启脚本即可。

需要单独启动后端并启用自动重载时，执行：

```powershell
.venv\Scripts\python.exe -m uvicorn decision_workflow.api.main:app --host 127.0.0.1 --port 8000 --reload
```

健康检查：`GET http://127.0.0.1:8000/api/health`。

## 前端开发与构建

```powershell
cd web
npm install
npm run dev
npm run build
```

开发服务器默认通过 `/api` 代理到 `http://127.0.0.1:8000`。可在 `web/.env` 中设置 `VITE_API_BASE_URL` 改写代理目标。前端文件大小提示使用 `VITE_MAX_UPLOAD_BYTES`，应与后端 `MAX_UPLOAD_BYTES` 保持一致。

## 环境变量

项目根目录的 `.env.example` 列出既有工作流和新增 API 使用的变量。将其复制为 `.env` 后填入本机配置。不要将密钥提交到仓库。

- LLM：`OPENAI_API_KEY`、`OPENAI_API_BASE`、`LLM_DEFAULT_MODEL`、`VL_MODEL`、`ITEM_MODEL`、`KG_MODEL`
- MongoDB：`MONGO_URL`、`MONGO_DB_NAME`
- Milvus：`MILVUS_URL`、`CHUNKS_COLLECTION`、`ITEM_NAME_COLLECTION`、`ENTITY_NAME_COLLECTION`
- MinIO：`MINIO_ENDPOINT`、`MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY`、`MINIO_BUCKET_NAME`
- 上传：`MAX_UPLOAD_BYTES`，默认 52428800（50 MiB）
- 其余 Embedding、MCP、MinerU 与本地模型变量见 `.env.example`

## API

### 聊天

- `POST /api/chat`
  - JSON：`{"session_id":"可选","query":"问题"}`
  - 返回：`session_id`、`answer`、`sources`、`item_names`
- `POST /api/chat/stream`
  - 同一 JSON 请求，响应 `text/event-stream`
  - `session`：`{"session_id":"..."}`
  - `status`：`{"stage":"analyzing|searching|fusing|reranking|generating","label":"阶段说明"}`
  - `token`：`{"content":"答案增量"}`
  - `sources`：`{"sources":[...]}`
  - `done`：`{"session_id":"...","answer":"完整答案","sources":[...],"item_names":[...]}`
  - `error`：`{"message":"用户可读错误"}`
  - 问题必须非空且不超过 4000 字符。
- `GET /api/sessions`：按最近更新倒序返回会话标题、消息数和时间。
- `GET /api/sessions/{session_id}/messages`：按时间升序返回消息及来源。
- `DELETE /api/sessions/{session_id}`：删除该会话消息，返回 `deleted_count`。

来源对象字段为 `index`、`title`、`url`、`source`、`chunk_id`、`snippet`、`score`。本地来源的 `url` 为 `null`。

### 知识导入

- `POST /api/import/tasks`：multipart 字段名 `file`，只接受 `.pdf` / `.md`；成功返回 HTTP 202 和 `task_id`。
- `GET /api/import/tasks`：按创建时间倒序列出任务。
- `GET /api/import/tasks/{task_id}`：返回单个任务，未知任务返回 404。
- `GET /api/import/tasks/{task_id}/events`：SSE 事件 `progress`、`done`、`error`。`done` 只包含商品名、文件标题和切片数。
- 上传文件保存在 `data/uploads/{task_id}/`。

## 限制

- 导入任务队列和状态保存在进程内存中，服务重启后任务列表会丢失。
- 导入使用一个线程池 worker 串行执行；当前仅支持单 worker 进程。不要以多个 Uvicorn worker 启动。
- 聊天与导入在不同线程路径执行，长时间导入不会阻塞 FastAPI 事件循环。
- MongoDB、Milvus、LLM、MinIO 和 MinerU 必须由部署环境提供；单元测试通过 mock 覆盖工作流边界，不代表真实外部服务可用。
