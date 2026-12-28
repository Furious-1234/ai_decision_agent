"""进程内导入任务队列；单 worker 串行执行。"""

import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from decision_workflow.processor.import_process.main_graph import create_import_graph
from decision_workflow.processor.import_process.state import create_default_state

logger = logging.getLogger(__name__)
TASK_LOCK = threading.Lock()
TASKS: Dict[str, Dict[str, Any]] = {}
IMPORT_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="import-task")
STAGE_LABELS = {
    "node_entry": "校验文件",
    "node_pdf_to_md": "PDF 转 Markdown",
    "node_md_img": "图片处理",
    "node_doc_split": "文档切片",
    "node_item_name_recognition": "商品名识别",
    "node_chunks_embedding": "向量化",
    "node_chunks_milvus": "写入向量库",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_filename(filename: str) -> str:
    """取跨平台 basename，并移除不适合保存的字符。"""
    cleaned = filename.replace("\\", "/").split("/")[-1].strip()
    cleaned = "".join(char for char in cleaned if char.isalnum() or char in "._- ").strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("文件名无效")
    suffix = Path(cleaned).suffix.lower()
    if suffix not in {".pdf", ".md"}:
        raise ValueError("仅支持 .pdf 和 .md 文件")
    return cleaned


def upload_root() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "uploads"


def max_upload_bytes() -> int:
    return int(os.getenv("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))


def create_task(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    clean_name = safe_filename(filename)
    if len(file_bytes) > max_upload_bytes():
        raise ValueError("文件超过大小限制")

    task_id = str(uuid.uuid4())
    task_dir = upload_root() / task_id
    task_dir.mkdir(parents=True, exist_ok=False)
    file_path = task_dir / clean_name
    file_path.write_bytes(file_bytes)
    created_at = now_iso()
    task = {
        "task_id": task_id,
        "filename": clean_name,
        "status": "queued",
        "stage": "排队中",
        "created_at": created_at,
        "updated_at": created_at,
        "summary": None,
        "error": None,
        "node": None,
        "events": [],
        "file_path": str(file_path),
        "file_dir": str(task_dir),
    }
    with TASK_LOCK:
        TASKS[task_id] = task
    response = public_task(task)
    IMPORT_EXECUTOR.submit(_run_task, task_id)
    return response


def public_task(task: Dict[str, Any]) -> Dict[str, Any]:
    return {key: task.get(key) for key in (
        "task_id", "filename", "status", "stage", "created_at", "updated_at",
        "summary", "error", "node",
    )}


def get_task(task_id: str) -> Optional[Dict[str, Any]]:
    with TASK_LOCK:
        task = TASKS.get(task_id)
        return public_task(task) if task else None


def list_tasks() -> list[Dict[str, Any]]:
    with TASK_LOCK:
        tasks = [public_task(task) for task in TASKS.values()]
    return sorted(tasks, key=lambda task: task["created_at"], reverse=True)


def task_events(task_id: str, from_index: int = 0):
    with TASK_LOCK:
        task = TASKS.get(task_id)
        if task is None:
            return None, 0
        return list(task["events"][from_index:]), len(task["events"])


def _append_event(task_id: str, event: str, data: Dict[str, Any]) -> None:
    with TASK_LOCK:
        task = TASKS[task_id]
        task["events"].append({"event": event, "data": data})
        task["updated_at"] = now_iso()


def _set_task(task_id: str, **values: Any) -> None:
    with TASK_LOCK:
        TASKS[task_id].update(values, updated_at=now_iso())


def _run_task(task_id: str) -> None:
    with TASK_LOCK:
        task = TASKS[task_id]
        file_path = task["file_path"]
        file_dir = task["file_dir"]
    _set_task(task_id, status="running", stage="校验文件")

    current_node = "node_entry"
    try:
        graph = create_import_graph()
        state = create_default_state(
            task_id=task_id,
            import_file_path=file_path,
            file_dir=file_dir,
        )
        for update in graph.stream(state, stream_mode="updates"):
            if isinstance(update, tuple) and len(update) == 2:
                update = update[1]
            if not isinstance(update, dict):
                continue
            for node_name, node_state in update.items():
                current_node = node_name
                label = STAGE_LABELS.get(node_name, node_name)
                _set_task(task_id, stage=label)
                _append_event(task_id, "progress", {
                    "stage": label,
                    "label": label,
                    "status": "running",
                })
                if isinstance(node_state, dict):
                    state.update(node_state)

        summary = {
            "item_name": state.get("item_name", ""),
            "file_title": state.get("file_title", Path(file_path).stem),
            "chunk_count": len(state.get("chunks") or []),
        }
        _set_task(task_id, status="success", stage="完成", summary=summary, error=None)
        _append_event(task_id, "progress", {
            "stage": "完成", "label": "导入完成", "status": "done",
        })
        _append_event(task_id, "done", {
            "task_id": task_id,
            "status": "success",
            **summary,
        })
    except Exception as exc:
        failed_node = getattr(exc, "node_name", "") or current_node
        logger.exception("导入任务失败 task_id=%s node=%s", task_id, failed_node)
        message = "导入处理失败，请检查文件或服务配置。"
        _set_task(
            task_id,
            status="failed",
            stage=STAGE_LABELS.get(failed_node, failed_node),
            error=message,
            node=failed_node,
        )
        _append_event(task_id, "progress", {
            "stage": STAGE_LABELS.get(failed_node, failed_node),
            "label": STAGE_LABELS.get(failed_node, failed_node),
            "status": "failed",
        })
        _append_event(task_id, "error", {
            "message": message,
            "node": failed_node,
            "task_id": task_id,
        })
