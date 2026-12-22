from query_process.base import NodeBase, T
from decision_workflow.processor.query_process.logger import logger
from query_process.state import QueryGraphState


class NodeAnswerOutput(NodeBase):

    name = "node_answer_output"

    def process(self, state: QueryGraphState) -> T:
        logger.info(f"--- {self.name} 节点调试 ---")
        return state


if __name__ == "__main__":
    pass
