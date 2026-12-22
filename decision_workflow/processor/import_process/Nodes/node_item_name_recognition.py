import json
import logging
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import MilvusClient, DataType

from processor.import_process.base import BaseNode, setup_logging
from processor.import_process.exceptions import StateFieldError
from processor.import_process.state import ImportGraphState
from utils.embedding_util import generate_embedding


class NodeItemNameRecognition(BaseNode):
    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):

        # 步骤 1: 输入校验: 校验 State 中的 `file_title` 和 `chunks`。
        file_title, chunks = self._step1_check_inputs(state)

        # 步骤 2: 构建上下文: 截取前 K 个切片作为 LLM 的识别素材。
        content = self.step2_get_content(chunks)

        # 步骤 3: 调用 LLM: 使用大模型识别商品名称，包含错误重试与兜底。 item_name
        item_name = self.step3_call_llm(file_title, content)

        # 步骤 4: 回填数据: 将识别结果更新回 State 和 Chunks 元数据。
        self.step4_backfill_data(state, chunks, item_name)

        # 步骤 5: 生成向量: 针对商品名称，调用 Embedding 模型生成 Dense/Sparse 向量。
        dense_vector, sparse_vector = self.step5_generate_vector(item_name)

        # 步骤 6: 保存结果: 将数据写入 Milvus 向量库，并处理幂等性（删除同名商品数据，避免重复存储）。
        self.step6_save_to_milvus(item_name, file_title, dense_vector, sparse_vector)

        return state

    def _step1_check_inputs(self, state):
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空")

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="分块内容不能为空")

        return file_title, chunks

    def step2_get_content(self, chunks):

        parts = []
        total_chars = 0

        for idx, chunk in enumerate(chunks[:self.config.item_name_chunk_k], start=1):
            # 1. 获取标题、内容
            file_tile = chunk.get("title").strip()
            content = chunk.get("content").strip()

            # 2. 格式化拼接切片内容：
            part = f"文档切片{idx}\n标题：{file_tile}\n内容: {content}"
            parts.append(part)

            # 3. 累计切面内容的长度
            total_chars += len(part)

            # 4. 判断是否超过最大长度
            if total_chars > self.config.item_name_chunk_size:
                self.logger.info("切片内容超过最大长度，停止切分")
                break

            # 5. 换行符拼接切面字符串
        content = "\n\n".join(parts)

        # 6. 对结果进行截断
        final_content = content[:self.config.item_name_chunk_size]

        return final_content

    def step3_call_llm(self, file_title, content):
        """调用大模型，识别商品名称"""
        # 1、构建大模型提示词（Prompt）
        prompt = f"""
                      请从以下信息中识别出商品名称与型号：
                      文件名：{file_title}
                      正文切片（用于辅助识别）：
                      {content}
                      要求：
                      1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
                      2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
                      3. 如果无法识别商品名称,请返回空字符串。
                      """
        # 2、初始化大模型客户端
        llm = init_chat_model(
            model=self.config.item_model,
            model_provider="openai",
            api_key=self.config.openai_api_key,
            base_url=self.config.openai_api_base
        )
        # 3、调用大模型
        result = llm.invoke([
            SystemMessage(content="你是一个商品名称识别专家，只要根据内容识别商品名称返回字符串。"),
            HumanMessage(content=prompt)
        ])

        # 4、获取大模型返回结果
        item_name: str = result.content.strip()
        # 5、如果识别结果为空字符串，则返回文件名称
        if not item_name:
            item_name = file_title
        return item_name

    def step4_backfill_data(self, state, chunks, item_name):
        # 1、把识别后的商品名称填充到全局状态中
        state["item_name"] = item_name
        # 2、把识别后的商品名称填充到每一个切片中
        for chunk in chunks:
            chunk["item_name"] = item_name
        # 3、更新状态对象的chunks（可选）
        state["chunks"] = chunks

    def step5_generate_vector(self, item_name):
        # 1、非空判断
        if not item_name:
            return None, None
        # 2、调用工具类获取稠密向量、稀疏向量
        result = generate_embedding([item_name])
        # 3、获取稠密向量、稀疏向量
        dense_vector = result.get("dense")[0]
        sparse_vector = result.get("sparse")[0]
        # 4、返回
        return dense_vector, sparse_vector

    def step6_save_to_milvus(self, item_name, file_title, dense_vector, sparse_vector):
        """将数据保存到Milvus向量库"""
        milvus_url = self.config.milvus_url
        collection_name = self.config.item_name_collection

        # 1. 创建milvus客户端对象
        client = MilvusClient(uri=milvus_url)

        # 2. 创建集合： 判断如果集合不存在则创建
        if not client.has_collection(collection_name=collection_name):
            # 创建schema
            schema, index_params = self._create_schema_and_index(client)

            # 创建集合（Schema + 索引）
            client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params
            )

        # 3. 幂等性处理：删除同名商品数据，避免重复存储
        delete_filter = f'item_name == "{item_name}"'  # 删除条件
        delete_res = client.delete(  # 删除数据的方法
            collection_name=collection_name,  # 集合名称
            filter=delete_filter,  # filter删除数据的过滤条件
        )
        # 成功删除同名，则打印删除同名商品数据
        print(f"已删除 {delete_res.get('delete_count', 0)} 条同名商品旧数据: {item_name}")


        # 4. 插入数据
        data = [
            {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector
            }
        ]
        client.insert(collection_name=collection_name, data=data)



    def _create_schema_and_index(self,client: MilvusClient)->tuple:
        # 【创建Schema约束: 描述集合的结构（有哪些字段、字段类型）】
        schema = client.create_schema()
        # 主键字段： id唯一、自增长
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        # 标量字段: 文件标题、商品名称
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
        # 向量字段: 稠密向量、稀疏向量
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        # 【创建索引】
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",  # 建立索引的字段
            index_name="dense_vector_index",  # 索引名称
            index_type="AUTOINDEX",  # 索引类型  https://milvus.io/docs/zh/hnsw.md
            metric_type="COSINE",  # 向量度量类型(L2/IP/COSINE)   什么情况判断相似
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",  # IP 和 BM25
        )
        return schema,index_params



if __name__ == "__main__":
    # 启用日志
    setup_logging()
    # 创建节点
    node = NodeItemNameRecognition()
    # 加载chunks.json文件, 文档切分后的结果。 测试使用
    chunks_path = Path(__file__).resolve().parents[4] / "docs" / "chunks" / "hak180产品安全手册chunks.json"
    # 读取配置内容
    chunks_str = chunks_path.read_text(encoding="utf-8")
    # 字符串转对象
    chunks = json.loads(chunks_str)
    # 上一个节点执行结果
    state = {
        "chunks": chunks,
        "file_title": "hak180产品安全手册"
    }
    # 执行节点
    result = node(state)
    # 格式化输出
    logging.getLogger().info(
        json.dumps(result, indent=4, ensure_ascii=False)
    )