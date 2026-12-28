import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSOR_DIR = PROJECT_ROOT / "decision_workflow" / "processor"
WORKFLOW_DIR = PROJECT_ROOT / "decision_workflow"
for path in (str(PROJECT_ROOT), str(PROCESSOR_DIR), str(WORKFLOW_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from decision_workflow.processor.query_process.Nodes.node_answer_output import (
    FALLBACK_ANSWER,
    NodeAnswerOutput,
)
from decision_workflow.processor.query_process.Nodes.node_item_name_confirm import (
    NodeItemNameConfirm,
)
from utils import mongo_history_utils


class AnswerNodeTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "session_id": "002",
            "original_query": "原始问题",
            "rewritten_query": "改写问题",
            "item_names": ["产品A"],
            "reranked_docs": [
                {
                    "chunk_id": 7,
                    "title": "本地说明书",
                    "content": "产品A支持连续打印。",
                    "source": "local",
                    "score": 0.91,
                },
                {
                    "chunk_id": None,
                    "title": "官网资料",
                    "content": "产品A的电源规格为220V。",
                    "source": "web_search",
                    "url": "https://example.com/product",
                    "score": 0.8,
                },
            ],
        }

    @patch("decision_workflow.processor.query_process.Nodes.node_answer_output.save_chat_message")
    @patch("decision_workflow.processor.query_process.Nodes.node_answer_output.get_llm_client")
    def test_existing_answer_bypasses_llm_and_mongo(self, get_llm, save):
        state = {"answer": "已有澄清", "session_id": "002"}
        self.assertIs(NodeAnswerOutput().process(state), state)
        get_llm.assert_not_called()
        save.assert_not_called()

    @patch("decision_workflow.processor.query_process.Nodes.node_answer_output.save_chat_message")
    @patch("decision_workflow.processor.query_process.Nodes.node_answer_output.get_llm_client")
    def test_empty_docs_returns_and_saves_fallback(self, get_llm, save):
        state = {"session_id": "002", "reranked_docs": []}
        result = NodeAnswerOutput().process(state)
        self.assertEqual(result["answer"], FALLBACK_ANSWER)
        self.assertEqual(result["sources"], [])
        get_llm.assert_not_called()
        save.assert_called_once()

    def test_sources_are_numbered_and_prompt_has_context(self):
        node = NodeAnswerOutput()
        sources, context = node._build_sources(self.state["reranked_docs"])
        self.assertEqual([source["index"] for source in sources], [1, 2])
        self.assertIsNone(sources[0]["url"])
        self.assertEqual(sources[1]["url"], "https://example.com/product")
        self.assertEqual(sources[0]["snippet"], "产品A支持连续打印。")
        self.assertIn("[1] 标题：本地说明书", context)

    @patch("decision_workflow.processor.query_process.Nodes.node_answer_output.save_chat_message")
    @patch("decision_workflow.processor.query_process.Nodes.node_answer_output.get_llm_client")
    def test_stream_and_invoke_return_same_answer_and_sources(self, get_llm, save):
        get_llm.return_value.invoke.return_value = SimpleNamespace(content="答案 [1]。")
        get_llm.return_value.stream.return_value = [
            SimpleNamespace(content="答案 "), SimpleNamespace(content="[1]。")
        ]
        non_stream = NodeAnswerOutput().process(dict(self.state))
        events = []
        streamed_state = {**self.state, "is_stream": True}
        with patch(
            "decision_workflow.processor.query_process.Nodes.node_answer_output.get_stream_writer",
            return_value=events.append,
        ):
            streamed = NodeAnswerOutput().process(streamed_state)

        self.assertEqual(non_stream["answer"], streamed["answer"])
        self.assertEqual(non_stream["sources"], streamed["sources"])
        self.assertEqual("".join(event["content"] for event in events), "答案 [1]。")
        self.assertEqual([event["type"] for event in events], ["answer_delta", "answer_delta"])
        self.assertEqual(save.call_count, 2)
        self.assertEqual(save.call_args.kwargs["sources"], streamed["sources"])
        self.assertEqual(save.call_args.kwargs["role"], "assistant")
        prompt = get_llm.return_value.invoke.call_args.args[0][1]["content"]
        self.assertIn("改写问题", prompt)
        self.assertIn("[1] 标题：本地说明书", prompt)


class HistoryTests(unittest.TestCase):
    def test_confirmation_saves_assistant_as_new_record_then_updates_user(self):
        calls = []

        def save(**kwargs):
            calls.append(kwargs)
            return "user-id"

        with patch(
            "decision_workflow.processor.query_process.Nodes.node_item_name_confirm.save_chat_message",
            side_effect=save,
        ):
            NodeItemNameConfirm()._step_8_write_history(
                {"answer": "请确认型号", "item_names": []},
                "002",
                "改写问题",
                "user-id",
            )
        self.assertEqual([call["role"] for call in calls], ["assistant", "user"])
        self.assertNotIn("message_id", calls[0])
        self.assertEqual(calls[1]["message_id"], "user-id")

    def test_get_recent_messages_returns_latest_limit_in_ascending_order(self):
        documents = [{"ts": index, "role": "user", "text": str(index)} for index in range(8)]

        class Cursor:
            def __init__(self, values):
                self.values = list(values)

            def sort(self, key, direction):
                self.values.sort(key=lambda item: item[key], reverse=direction < 0)
                return self

            def limit(self, count):
                self.values = self.values[:count]
                return self

            def __iter__(self):
                return iter(self.values)

        fake_tool = SimpleNamespace(
            chat_message=SimpleNamespace(find=lambda query: Cursor(documents))
        )
        with patch.object(mongo_history_utils, "get_history_mongo_tool", return_value=fake_tool):
            messages = mongo_history_utils.get_recent_messages("002", limit=3)
        self.assertEqual([message["ts"] for message in messages], [5, 6, 7])
        self.assertTrue(all(message["sources"] == [] for message in messages))

    def test_update_keeps_original_timestamp_and_accepts_sources(self):
        update_one = Mock()
        fake_tool = SimpleNamespace(chat_message=SimpleNamespace(update_one=update_one))
        with patch.object(mongo_history_utils, "get_history_mongo_tool", return_value=fake_tool):
            mongo_history_utils.save_chat_message(
                "002", "user", "问题", message_id="0123456789abcdef01234567"
            )
        update_doc = update_one.call_args.args[1]["$set"]
        self.assertNotIn("ts", update_doc)
        self.assertEqual(update_doc["sources"], [])


if __name__ == "__main__":
    unittest.main()
