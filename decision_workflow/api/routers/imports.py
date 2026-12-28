import asyncio
import json
import logging
import time
from typing import AsyncIterator

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from decision_workflow.api.services.import_tasks import (
    create_task,
    get_task,
    list_tasks,
    max_upload_bytes,
    task_events,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/import", tags=["imports"])


def _event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/tasks", status_code=202)
async def upload_import(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="请选择文件")
    chunks = []
    size = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > max_upload_bytes():
            raise HTTPException(status_code=413, detail="文件超过大小限制")
        chunks.append(chunk)
    try:
        task = await asyncio.to_thread(create_task, file.filename, b"".join(chunks))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "task_id": task["task_id"],
        "filename": task["filename"],
        "status": task["status"],
    }


@router.get("/tasks")
def tasks():
    return list_tasks()


@router.get("/tasks/{task_id}")
def task(task_id: str):
    result = get_task(task_id)
    if result is None:
        raise HTTPException(status_code=404, detail="导入任务不存在")
    return result


@router.get("/tasks/{task_id}/events")
async def task_event_stream(task_id: str):
    if get_task(task_id) is None:
        raise HTTPException(status_code=404, detail="导入任务不存在")

    async def event_stream() -> AsyncIterator[str]:
        index = 0
        last_keepalive = time.monotonic()
        while True:
            current = get_task(task_id)
            if current is None:
                yield _event("error", {"message": "导入任务不存在", "task_id": task_id})
                return
            events, total = task_events(task_id, index)
            for item in events:
                index += 1
                yield _event(item["event"], item["data"])
            if current["status"] in {"success", "failed"} and index >= total:
                return
            if time.monotonic() - last_keepalive >= 15:
                yield ": keep-alive\n\n"
                last_keepalive = time.monotonic()
            await asyncio.sleep(0.4)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
