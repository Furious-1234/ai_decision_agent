"""根据重排后的资料生成答案并保存助手消息。"""

from typing import Any, Dict, List, Optional

from langgraph.config import get_stream_writer

from decision_workflow.prompts.answer_output_prompt import (
    ANSWER_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
)
from query_process.base import NodeBase, T
from query_process.state import QueryGraphState
from decision_workflow.processor.query_process.logger import logger
from utils.llm_util import get_llm_client
from utils.mongo_history_utils import save_chat_message


MAX_DOCUMENT_CHARS = 4000
MAX_CONTEXT_CHARS = 18000
SOURCE_SNIPPET_CHARS = 400
FALLBACK_ANSWER = "未在知识库和网络搜索结果中找到足够信息，请补充型号或换个问法。"


class NodeAnswerOutput(NodeBase):
    name = "node_answer_output"

    def process(self, state: QueryGraphState) -> T:
        logger.info("--- %s 节点调试 ---", self.name)

        # 商品确认/澄清文案已由上游节点写入历史，直接透传。
        if state.get("answer"):
            return state

        sources, context = self._build_sources(state.get("reranked_docs") or [])
        if not sources:
            state["prompt"] = ""
            state["answer"] = FALLBACK_ANSWER
            state["sources"] = []
            self._save_assistant_message(state)
            return state

        question = state.get("rewritten_query") or state.get("original_query") or ""
        prompt = ANSWER_PROMPT_TEMPLATE.format(
            question=question,
            item_names="、".join(state.get("item_names") or []) or "未指定",
            context=context,
        )
        state["prompt"] = prompt
        answer = self._generate_answer(prompt, bool(state.get("is_stream")))
        if not answer:
            logger.warning("LLM 返回了空答案，使用兜底文案")
            answer = FALLBACK_ANSWER

        state["answer"] = answer
        state["sources"] = sources
        self._save_assistant_message(state)
        return state

    def _build_sources(self, docs: List[Dict[str, Any]]):
        sources: List[Dict[str, Any]] = []
        context_parts: List[str] = []
        seen_chunks = set()
        seen_urls = set()
        total_chars = 0

        for doc in docs:
            chunk_id = doc.get("chunk_id")
            url = doc.get("url")
            if chunk_id is not None and chunk_id in seen_chunks:
                continue
            if url and url in seen_urls:
                continue

            content = str(doc.get("content") or "")[:MAX_DOCUMENT_CHARS]
            if not content:
                continue
            title = str(doc.get("title") or "未命名资料")
            source_type = doc.get("source")
            if source_type not in {"local", "web_search"}:
                source_type = "web_search" if url else "local"
            index = len(sources) + 1
            source = {
                "index": index,
                "title": title,
                "url": url or None,
                "source": source_type,
                "chunk_id": chunk_id,
                "snippet": content[:SOURCE_SNIPPET_CHARS],
                "score": doc.get("score"),
            }
            part = (
                f"[{index}] 标题：{title}\n来源：{source_type}\n"
                f"URL：{url or '无'}\n内容：{content}"
            )
            remaining = MAX_CONTEXT_CHARS - total_chars
            if remaining <= 0:
                break
            if len(part) > remaining:
                part = part[:remaining]
                source["snippet"] = source["snippet"][:remaining]
            sources.append(source)
            context_parts.append(part)
            total_chars += len(part)
            if chunk_id is not None:
                seen_chunks.add(chunk_id)
            if url:
                seen_urls.add(url)

        return sources, "\n\n".join(context_parts)

    def _generate_answer(self, prompt: str, is_stream: bool) -> str:
        llm = get_llm_client()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        if not is_stream:
            response = llm.invoke(messages)
            return self._message_text(response)

        try:
            writer = get_stream_writer()
        except (RuntimeError, LookupError):
            # 直接调用节点或 updates-only 模式没有 custom writer 时仍完成生成。
            writer = None

        parts = []
        for chunk in llm.stream(messages):
            text = self._message_text(chunk)
            if not text:
                continue
            parts.append(text)
            if writer is not None:
                writer({"type": "answer_delta", "content": text})
        return "".join(parts)

    @staticmethod
    def _message_text(message: Any) -> str:
        content = getattr(message, "content", message)
        if isinstance(content, str):
            return content.strip() if not hasattr(message, "content") else content
        if isinstance(content, list):
            return "".join(
                item.get("text", "") for item in content if isinstance(item, dict)
            )
        return str(content or "")

    @staticmethod
    def _save_assistant_message(state: QueryGraphState) -> None:
        save_chat_message(
            session_id=state["session_id"],
            role="assistant",
            text=state["answer"],
            rewritten_query=state.get("rewritten_query") or "",
            item_names=state.get("item_names") or [],
            sources=state.get("sources") or [],
        )


if __name__ == "__main__":
    pass
