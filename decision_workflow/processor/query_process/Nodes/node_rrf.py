import json

from query_process.base import NodeBase, T
from decision_workflow.processor.query_process.logger import logger
from query_process.state import QueryGraphState


class NodeRrf(NodeBase):
    name = "node_rrf"

    def process(self, state: QueryGraphState) -> T:
        logger.info(f"--- {self.name} 节点调试 ---")

        # 获取普通向量检索和hyde向量检索的 chunks
        embedding_chunks = state.get("embedding_chunks", [])
        hyde_embedding_chunks = state.get("hyde_embedding_chunks", [])
        # 提取 chunks 中的 entity 字段
        embedding_chunks_list = [doc.get("entity") for doc in embedding_chunks]
        hyde_embedding_chunks_list = [doc.get("entity") for doc in hyde_embedding_chunks]

        # 构建 rrf 输入，设置两个检索的权重都为1
        rrf_inputs = [(embedding_chunks_list, 1), (hyde_embedding_chunks_list, 1)]

        rrf_merge_results = self.rrf_merge(rrf_inputs)

        # 将结果保存到 state 中
        state["rrf_chunks"] = rrf_merge_results

        return state

    def rrf_merge(self, rrf_inputs, k: int = 60):

        # 保存每个 chunk 的分数  如：{"chunk_1":0.9999, "chunk_2":0.9998}
        chunk_scores = {}
        # 存放所有chunk文档数据    如：{"chunk_1":{"chunk_id":"chunk_1", "content":"向量搜索结果#1"}，"chunk_2 : {...}}
        chunk_data = {}

        for chunks, weight in rrf_inputs:
            for rank, doc in enumerate(chunks, start=1):
                chunk_id = doc.get("chunk_id")
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (rank + k)  # 累加分数

                chunk_data.setdefault(chunk_id, doc)  # 保留第一个的原始数据，不覆盖

        #  封装结果为[(doc1, score1), (doc2, score2), ...]的列表
        unsorted_results = [(chunk_data[chunk_id], score) for chunk_id, score in chunk_scores.items()]
        # 按照分数从高到低排序
        sorted_results = sorted(unsorted_results, key=lambda x: x[1], reverse=True) # x:x[1]  x 表示元组，x[1] 表示元组的第二个元素
        # 最后返回的结果不要分数，只保留文档数据
        final_result = [doc for doc, _ in sorted_results]   #  _  占位符，表示忽略分数
        return final_result


if __name__ == "__main__":
    node = NodeRrf()
    # 模拟 state 数据
    state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#3"}},
        ]
    }
    result = node(state)
    logger.info(json.dumps(result, indent=4, ensure_ascii=False))
