import json

from config.milvus_config import milvus_configuration
from query_process.base import NodeBase, T
from decision_workflow.processor.query_process.logger import logger
from query_process.state import QueryGraphState
from utils.embedding_util import generate_embedding
from utils.milvus_util import create_hybrid_search_requests, hybrid_search, init_milvus_client


class NodeSearchEmbedding(NodeBase):
    name = "node_search_embedding"

    def process(self, state: QueryGraphState) -> T:
        logger.info(f"--- {self.name} 节点调试 ---")
        # 1、获取已经确认的商品名称 + 改写后的用户问题
        item_names = state.get("item_names")
        rewritten_query = state.get("rewritten_query")
        # 2、将用户问题进行向量化
        query_embedding = generate_embedding([rewritten_query])
        dense_vector = query_embedding.get("dense")[0]
        sparse_vector = query_embedding.get("sparse")[0]
        # 3、创建混合向量搜索请求对象
        search_request = create_hybrid_search_requests(
            dense_vector,
            sparse_vector,
            expr=f"item_name in {item_names}",  # 搜索条件
            limit=5
        )
        # 4、执行混合向量搜索
        milvus_client = init_milvus_client()
        search_result = hybrid_search(
            client=milvus_client,
            collection_name=milvus_configuration.chunks_collection,
            reqs=search_request,
            ranker_weights=(0.8,0.2),
            output_fields=["chunk_id", "item_name", "content"],
        )
        # 5、获取搜索结果
        results = search_result[0] if search_result else []

        return {"embedding_chunks": results}


if __name__ == "__main__":
    node = NodeSearchEmbedding()
    state ={
        "item_names": ["HAK 180 烫金机"],
        "rewritten_query": "HAk 180 烫金机是什么？"
    }
    result = node(state)

    logger.info(json.dumps(result, indent=4, ensure_ascii=False))
