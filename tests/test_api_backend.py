import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_path in (
    PROJECT_ROOT,
    PROJECT_ROOT / "decision_workflow" / "processor",
    PROJECT_ROOT / "decision_workflow",
):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from fastapi.testclient import TestClient

from decision_workflow.api.main import app
from decision_workflow.api.routers import chat as chat_router
from decision_workflow.api.routers.chat import _sse
from decision_workflow.api.services import import_tasks


class ApiRouteTests(unittest.TestCase):
    def test_health_and_chat_validation(self):
        client = TestClient(app)
        self.assertEqual(client.get("/api/health").status_code, 200)
        empty = client.post("/api/chat", json={"query": "   "})
        too_long = client.post("/api/chat", json={"query": "x" * 4001})
        self.assertEqual(empty.status_code, 400)
        self.assertEqual(too_long.status_code, 400)

    def test_sse_event_has_event_name_and_json_data(self):
        output = _sse("token", {"content": "你好"})
        self.assertTrue(output.startswith("event: token\ndata: "))
        self.assertTrue(output.endswith("\n\n"))
        self.assertIn('"content": "你好"', output)

    def test_chat_stream_forwards_expected_event_names(self):
        outputs = iter([
            ("updates", {"node_item_name_confirm": {"rewritten_query": "问题"}}),
            ("custom", {"type": "answer_delta", "content": "答案"}),
            ("updates", {"node_answer_output": {
                "answer": "答案", "sources": [], "item_names": [],
            }}),
        ])
        with patch.object(chat_router.query_graph, "stream_events", return_value=outputs):
            response = TestClient(app).post(
                "/api/chat/stream", json={"session_id": "002", "query": "测试问题"}
            )
        self.assertEqual(response.status_code, 200)
        for event in ("session", "status", "token", "sources", "done"):
            self.assertIn(f"event: {event}", response.text)
        self.assertIn('"answer": "答案"', response.text)

    def test_unsupported_upload_is_rejected_without_creating_task(self):
        response = TestClient(app).post(
            "/api/import/tasks",
            files={"file": ("unsupported.txt", b"text", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)


class ImportTaskTests(unittest.TestCase):
    def test_filename_cleans_path_and_rejects_bad_extension(self):
        self.assertEqual(import_tasks.safe_filename("C:\\temp\\demo file.md"), "demo file.md")
        with self.assertRaises(ValueError):
            import_tasks.safe_filename("../../bad.exe")

    def test_task_transitions_from_queued_to_success(self):
        task_id = "test-task"
        fake_graph = SimpleNamespace(
            stream=lambda state, stream_mode: iter([
                {"node_entry": {}},
                {"node_chunks_milvus": {"item_name": "产品A", "file_title": "手册", "chunks": [{}, {}]}},
            ])
        )
        task = {
            "task_id": task_id,
            "filename": "manual.md",
            "status": "queued",
            "stage": "排队中",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "summary": None,
            "error": None,
            "node": None,
            "events": [],
            "file_path": "C:\\temp\\manual.md",
            "file_dir": "C:\\temp",
        }
        with import_tasks.TASK_LOCK:
            import_tasks.TASKS[task_id] = task
        try:
            with patch.object(import_tasks, "create_import_graph", return_value=fake_graph), patch.object(
                import_tasks, "create_default_state", return_value={}
            ):
                import_tasks._run_task(task_id)
            result = import_tasks.get_task(task_id)
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["summary"]["chunk_count"], 2)
            events, total = import_tasks.task_events(task_id)
            self.assertEqual(events[-1]["event"], "done")
            self.assertGreaterEqual(total, 3)
        finally:
            with import_tasks.TASK_LOCK:
                import_tasks.TASKS.pop(task_id, None)

    def test_task_failure_records_stage_and_error(self):
        task_id = "failed-task"
        fake_graph = SimpleNamespace(
            stream=lambda state, stream_mode: (_ for _ in ()).throw(
                RuntimeError("service failed")
            )
        )
        task = {
            "task_id": task_id, "filename": "manual.md", "status": "queued",
            "stage": "排队中", "created_at": "now", "updated_at": "now",
            "summary": None, "error": None, "node": None, "events": [],
            "file_path": "C:\\temp\\manual.md", "file_dir": "C:\\temp",
        }
        with import_tasks.TASK_LOCK:
            import_tasks.TASKS[task_id] = task
        try:
            with patch.object(import_tasks, "create_import_graph", return_value=fake_graph), patch.object(
                import_tasks, "create_default_state", return_value={}
            ):
                import_tasks._run_task(task_id)
            result = import_tasks.get_task(task_id)
            self.assertEqual(result["status"], "failed")
            self.assertTrue(result["error"])
            self.assertEqual(result["node"], "node_entry")
            events, _ = import_tasks.task_events(task_id)
            self.assertEqual(events[-1]["event"], "error")
        finally:
            with import_tasks.TASK_LOCK:
                import_tasks.TASKS.pop(task_id, None)


if __name__ == "__main__":
    unittest.main()
