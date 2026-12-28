import asyncio
import json
import logging
import uuid
from typing import Any, Dict

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from decision_workflow.api.schemas import ChatRequest
from query_process.query_main_graph import QueryGraph
from utils.mongo_history_utils import clear_history, get_session_messages, list_chat_sessions

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])
query_graph = QueryGraph()
STAGE_BY_NODE = {
    "node_item_name_confirm": ("analyzing", "正在分析问题"),
    "node_search_embedding": ("searching", "正在检索知识库"),
    "node_search_embedding_hyde": ("searching", "正在检索知识库"),
    "node_web_search_mcp": ("searching", "正在搜索网络资料"),
    "node_rrf": ("fusing", "正在融合检索结果"),
    "node_rerank": ("reranking", "正在重排资料"),
    "node_answer_output": ("generating", "正在生成回答"),
}


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@router.post("/chat/stream")
async def chat_stream(payload: ChatRequest):
    session_id = payload.session_id or str(uuid.uuid4())
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Dict[str, Any]]] = asyncio.Queue()
    disconnected = asyncio.Event()

    def publish(event: str, data: Dict[str, Any]) -> None:
        if disconnected.is_set():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (event, data))
        except RuntimeError:
            return

    def run_graph() -> None:
        state: Dict[str, Any] = {
            "session_id": session_id,
            "original_query": payload.query,
            "is_stream": True,
        }
        publish("status", {"stage": "analyzing", "label": "正在分析问题"})
        try:
            for output in query_graph.stream_events(state):
                mode, value = output if isinstance(output, tuple) and len(output) == 2 else ("updates", output)
                if mode == "custom":
                    if isinstance(value, dict) and value.get("type") == "answer_delta":
                        publish("token", {"content": str(value.get("content") or "")})
                    continue
                if not isinstance(value, dict):
                    continue
                for node_name, update in value.items():
                    stage = STAGE_BY_NODE.get(node_name)
                    if stage:
                        publish("status", {"stage": stage[0], "label": stage[1]})
                    if isinstance(update, dict):
                        state.update(update)
            answer = state.get("answer", "")
            sources = state.get("sources") or []
            item_names = state.get("item_names") or []
            publish("sources", {"sources": sources})
            publish("done", {
                "session_id": session_id,
                "answer": answer,
                "sources": sources,
                "item_names": item_names,
            })
        except Exception:
            logger.exception("聊天流式请求失败 session_id=%s", session_id)
            publish("error", {"message": "问答暂时不可用，请稍后重试。"})

    async def event_stream():
        worker = asyncio.create_task(asyncio.to_thread(run_graph))
        yield _sse("session", {"session_id": session_id})
        try:
            while True:
                try:
                    event, data = await asyncio.wait_for(queue.get(), timeout=15)
                    yield _sse(event, data)
                    if event in {"done", "error"}:
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                if worker.done() and queue.empty():
                    break
        finally:
            disconnected.set()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/chat")
async def chat(payload: ChatRequest):
    session_id = payload.session_id or str(uuid.uuid4())
    state = {
        "session_id": session_id,
        "original_query": payload.query,
        "is_stream": False,
    }
    result = await asyncio.to_thread(query_graph.run, state)
    return {
        "session_id": session_id,
        "answer": result.get("answer", ""),
        "sources": result.get("sources") or [],
        "item_names": result.get("item_names") or [],
    }


@router.get("/sessions")
def sessions():
    return list_chat_sessions()


@router.get("/sessions/{session_id}/messages")
def session_messages(session_id: str):
    messages = get_session_messages(session_id)
    if not messages:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="会话不存在")
    return [
        {
            "id": message["id"],
            "role": message.get("role", ""),
            "text": message.get("text", ""),
            "rewritten_query": message.get("rewritten_query", ""),
            "item_names": message.get("item_names") or [],
            "sources": message.get("sources") or [],
            "ts": message.get("ts"),
        }
        for message in messages
    ]


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    if not get_session_messages(session_id):
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"deleted_count": clear_history(session_id)}
