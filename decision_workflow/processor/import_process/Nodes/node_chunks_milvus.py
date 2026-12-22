from pymilvus import DataType, MilvusClient

from processor.import_process.base import BaseNode, setup_logging
from processor.import_process.exceptions import StateFieldError, MilvusError
from processor.import_process.state import ImportGraphState


class NodeChunksMilvus(BaseNode):
    """
    文档切片向量化节点
    """
    # 节点名称
    name = "node_chunks_milvus"
    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1、数据校验：校验chunks是否为空； chunks类型必须是list
        chunks, vector_dimension = self._validate_input(state)

        # 2. 创建milvus集合
        client = self._step2_create_collection(vector_dimension)

        # 3. 根据item_name(文件名),删除同名的旧数据
        self._step3_delete_by_item_name(client, chunks)
        
        # 4. 插入数据
        chunks = self._step4_insert_data(client, chunks)

        # 5. 更新state
        state["chunks"] = chunks
        return state

    def _validate_input(self, state: ImportGraphState):
        # 1、数据校验：校验chunks是否为空； chunks类型必须是list
        chunks = state.get("chunks")
        # 1.1 非空校验
        if not chunks:
            raise StateFieldError(field_name="chunks", message="文档切片列表不能为空！", node_name=self.name)
        # 1.2 类型校验
        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="文档切片列表类型必须是list！", node_name=self.name)
        # 1.3 长度校验
        if len(chunks) == 0:
            raise StateFieldError(field_name="chunks", message="文档切片列表不能为空！", node_name=self.name)
        # 获取稠密向量的维度
        first_chunk = chunks[0]
        vector_dimension = len(first_chunk.get("dense_vector"))
        return chunks, vector_dimension

    def _step2_create_collection(self, vector_dimension):

        # 1. 创建milvus客户端
        client = MilvusClient(uri=self.config.milvus_url)
        if not client:
            raise MilvusError(message="初始化milvus客户端错误")

        # 2. 创建集合： 集合不存在创建
        collection_name = self.config.chunks_collection
        if not client.has_collection(collection_name):
            # 创建集合
            self._create_chunks_collection(collection_name, client, vector_dimension)

        return client

    def _create_chunks_collection(self, collections_name, client, vector_dimension):

        # 1. 创建schema
        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
        # 2. 创建列
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)  # 切片内容
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=100)  # 切片标题
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=100)  # 父标题
        schema.add_field(field_name="part", datatype=DataType.INT64, default_value=0)  # 分片编号
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)  # 源文件标题
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)  # 商品名称（幂等性依据）
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)  # 稀疏向量
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=vector_dimension)  # 稠密向量

        # 3. 创建索引
        index_params = client.prepare_index_params()
        # 稠密向量索引：AUTOINDEX自动选最优索引类型+余弦相似度（语义检索常用）
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",
            metric_type="COSINE"
        )
        # 稀疏向量索引：专用SPARSE_INVERTED_INDEX+内积（IP），适配稀疏向量检索
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_inverted_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"}
        )

        # 创建集合
        client.create_collection(
            collection_name=collections_name,
            schema=schema,
            index_params=index_params
        )

    def _step3_delete_by_item_name(self, client, chunks):

        # 1. 获取item_name
        item_name = chunks[0].get("item_name", "")

        # 2. 根据item_name删除已存在的切片
        client.delete(collection_name=self.config.chunks_collection, filter=f"item_name=='{item_name}'")

    def _step4_insert_data(self, client, chunks):

        result = client.insert(collection_name=self.config.chunks_collection, data=chunks)
        print(result)
        # result = {'insert_count': 9, 'ids': [470108866710305065, 4701088667....]}

        # 获取插入结果，回填到chunks中
        insert_chunk_ids = result.get("ids", [])
        if insert_chunk_ids:
            for i, chunk_id in enumerate(insert_chunk_ids):
                # 给每个分片添加chunk_id字段，与milvus中分片存储的主键id对应
                chunks[i]["chunk_id"] = chunk_id

        return chunks
        

if __name__ == "__main__":
    setup_logging()
    node = NodeChunksMilvus()



