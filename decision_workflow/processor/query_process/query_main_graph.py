import json

from langgraph.constants import START, END
from langgraph.graph import StateGraph

from query_process.logger import logger
from query_process.Nodes.node_answer_output import NodeAnswerOutput
from query_process.Nodes.node_item_name_confirm import NodeItemNameConfirm
from query_process.Nodes.node_rerank import NodeRerank
from query_process.Nodes.node_rrf import NodeRrf
from query_process.Nodes.node_search_embedding import NodeSearchEmbedding
from query_process.Nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from query_process.Nodes.node_web_search_mcp import NodeWebSearchMcp
from query_process.state import QueryGraphState


class QueryGraph:
    def __init__(self):
        # 初始化图对象
        self.graph = StateGraph(QueryGraphState)
        # 添加节点
        self._add_nodes()
        # 添加边
        self._add_edges()
        # 4、编译后的图对象（ 提供编译方法，首次调用时候执行执行编译操作 ）
        self._compiled_graph = None

    def _add_nodes(self):
        # 意图确认节点、向量检索节点、假设性文档搜索、web搜索节点、rrf节点、rerank节点、答案输出节点
        self.graph.add_node("node_item_name_confirm", NodeItemNameConfirm())
        self.graph.add_node("node_search_embedding", NodeSearchEmbedding())
        self.graph.add_node("node_search_embedding_hyde", NodeSearchEmbeddingHyde())
        self.graph.add_node("node_web_search_mcp", NodeWebSearchMcp())
        self.graph.add_node("node_rrf", NodeRrf())
        self.graph.add_node("node_rerank", NodeRerank())
        self.graph.add_node("node_answer_output", NodeAnswerOutput())

    def _router_confirm(self, state: QueryGraphState):
        # 根据状态判断后续流转分支
        answer = state.get("answer")
        if answer:
            return "node_answer_output"  # 跳转输出节点
        else:
            # 多路搜索结果合并
            return ["node_search_embedding", "node_search_embedding_hyde", "node_web_search_mcp"]

    def _add_edges(self):
        # 1. 添加边，设置入口节点
        self.graph.add_edge(START, "node_item_name_confirm")
        # 2. 添加条件边
        self.graph.add_conditional_edges(
            # 条件边的起始节点
            source="node_item_name_confirm",
            # 条件边的路由函数
            path=self._router_confirm,
            # 条件边的路由映射
            path_map={
                # (路由函数返回key) : (节点别名)
                "node_answer_output": "node_answer_output",
                "node_search_embedding": "node_search_embedding",
                "node_search_embedding_hyde": "node_search_embedding_hyde",
                "node_web_search_mcp": "node_web_search_mcp"
            }
        )

        # 3. 多路搜索结果合并 配置
        self.graph.add_edge("node_search_embedding", "node_rrf")
        self.graph.add_edge("node_search_embedding_hyde", "node_rrf")
        self.graph.add_edge("node_web_search_mcp", "node_rrf")

        # 4. 排序、重排、答案、结束
        self.graph.add_edge("node_rrf", "node_rerank")
        self.graph.add_edge("node_rerank", "node_answer_output")
        self.graph.add_edge("node_answer_output", END)

    def compile(self):
        """编译工作流图"""
        if not self._compiled_graph:
            # 图没有编译，执行编译操作
            self._compiled_graph = self.graph.compile()
        # 如果图已经编译，直接返回。 避免重复编译。
        return self._compiled_graph

    def run(self, state: QueryGraphState, stream: bool = False):
        """运行工作流图"""
        # 如果图没有编译，执行编译操作
        if not self._compiled_graph:
            self.compile()
        # 运行图
        if stream:
            return self._compiled_graph.stream(state)  # 流式运行图
        else:
            return self._compiled_graph.invoke(state)  # 非流式运行图

    def stream_events(self, state: QueryGraphState):
        """为 API 返回节点更新与自定义答案增量事件。"""
        if not self._compiled_graph:
            self.compile()
        stream_state = {**state, "is_stream": True}
        return self._compiled_graph.stream(
            stream_state,
            stream_mode=["updates", "custom"],
        )


if __name__ == "__main__":
    # 创建工作流图对象
    workflow = QueryGraph()
    # 构造state状态，输入数据
    state = {
        "session_id": "002",
        "original_query": "HAK 180 烫金机是什么？"
    }
    # 运行工作流-1-非流式
    result = workflow.run(state)
    # print(result)
    logger.info(json.dumps(result, indent=4, ensure_ascii=False, default=str))

    # 运行工作流-2-流式
    # for chunk in workflow.run(state, stream=True):
    #     print(chunk)
