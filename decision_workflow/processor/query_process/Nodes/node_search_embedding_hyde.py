from query_process.base import NodeBase, T
from decision_workflow.processor.query_process.logger import logger
from query_process.state import QueryGraphState


class NodeSearchEmbeddingHyde(NodeBase):

    name = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> T:
        logger.info(f"--- {self.name} 节点调试 ---")
        return {"hyde_embedding_chunks": []}


if __name__ == "__main__":
    pass
