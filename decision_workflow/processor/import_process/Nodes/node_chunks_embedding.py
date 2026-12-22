import json
import logging
from pathlib import Path
from typing import Any

from processor.import_process.base import BaseNode, T, setup_logging
from processor.import_process.exceptions import StateFieldError
from processor.import_process.state import ImportGraphState
from utils.embedding_util import generate_embedding


class NodeChunksEmbedding(BaseNode):
    name = "NodeChunksEmbedding"

    def process(self, state: ImportGraphState):

        # 步骤 1：输入数据有效性校验
        chunks = self._step1_input_data_validation(state)

        # 步骤 2：批量生成切片向量
        chunks_vector = self._step2_generate_vectors(chunks)

        # 步骤 3：更新状态
        state["chunks"] = chunks_vector

        return state

    def _step1_input_data_validation(self, state):

        chunks = state.get("chunks")

        # 2. 非空校验
        if not chunks:
            raise StateFieldError(field_name="chunks", message="切片列表不能为空")

        # 3. 类型校验
        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="切片类型必须是列表")

        return chunks

    def _step2_generate_vectors(self, chunks):

        # 每次处理5个切片
        batch_size = 5
        # 最终生成的向量切片列表
        chunks_vector = []

        for i in range(0, len(chunks), batch_size):
            # 每次取5个切片
            batch_chunks = chunks[i:i + batch_size]

            input_text = []
            for chunk in batch_chunks:
                # 获取item_name 和 content
                item_name = chunk.get("item_name")
                content = chunk.get("content")
                # 构造输入文本，包含item_name和content，如果item_name为空则只使用content
                input_text.append(f"{item_name}\n{content}" if item_name else content)

            # 生成向量
            doc_embeddings = generate_embedding(input_text)
            # 遍历得到每一个文档的稠密、稀疏向量
            for j, doc in enumerate(batch_chunks):
                # 获取稠密向量
                dense_vector = doc_embeddings.get("dense")[j]
                # 获取稀疏向量
                sparse_vector = doc_embeddings.get("sparse")[j]
                # 文档拷贝
                item = doc.copy()
                item["dense_vector"] = dense_vector
                item["sparse_vector"] = sparse_vector
                chunks_vector.append(item)

        return chunks_vector

if __name__ == "__main__":
    setup_logging()
    node = NodeChunksEmbedding()

    # 加载chunks.json文件, 文档切分后的结果。 测试使用
    chunks_path = Path(__file__).resolve().parents[4] / "docs" /"chunks" / "chunks_item.json"
    # 读取配置内容
    chunks_str = chunks_path.read_text(encoding="utf-8")
    # 字符串转对象
    chunks = json.loads(chunks_str)

    state = {
        "chunks": chunks
    }

    result = node(state)
    # 格式化输出
    logging.getLogger().info(
        json.dumps(result, indent=4, ensure_ascii=False)
    )



