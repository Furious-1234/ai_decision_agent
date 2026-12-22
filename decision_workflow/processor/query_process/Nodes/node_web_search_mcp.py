from query_process.base import NodeBase, T
from query_process.state import QueryGraphState
from decision_workflow.processor.query_process.logger import logger

class NodeWebSearchMcp(NodeBase):

    name = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> T:
        logger.info(f"--- {self.name} 节点调试 ---")
        return {"web_search_docs": []}


if __name__ == "__main__":
    pass
