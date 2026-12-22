from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from decision_workflow.config.embedding_config import embedding_config


# BGE-M3模型单例对象
_bge_m3_ef = None

def get_bge_m3_ef():
    """
      获取BGE-M3模型单例对象，自动加载环境变量配置
      :return: 初始化完成的BGEM3EmbeddingFunction实例
      """
    global _bge_m3_ef

    if _bge_m3_ef is  not None:
        return _bge_m3_ef

    # 从环境变量加载配置
    model_name = embedding_config.bge_m3_path
    device = embedding_config.bge_device
    use_fp16 = embedding_config.bge_fp16

    # 如果模型没有被提前下载，会自动下载
    _bge_m3_ef = BGEM3EmbeddingFunction(
        model_name=model_name,
        device=device,
        use_fp16=use_fp16
    )
    return _bge_m3_ef


def generate_embedding(texts: list[str]):
    """
      为文本生成向量嵌入
      :param texts: 要生成嵌入的文本列表
      :return: 包含dense和sparse向量的字典
      """
    # 获取BGE-M3模型单例对象
    model = get_bge_m3_ef()
    # 调用模型生成向量嵌入
    result = model.encode_documents(texts)
    # 获取稠密向量部分
    dense_obj = result.get("dense")
    # 获取稀疏向量部分
    sparse_obj = result.get("sparse")
    # 最终存储的稀疏向量
    sparse = []
    for i in range(len(texts)):
        sparse_data = sparse_obj.data[sparse_obj.indptr[i]: sparse_obj.indptr[i + 1]].tolist()
        sparse_indices = sparse_obj.indices[sparse_obj.indptr[i]: sparse_obj.indptr[i + 1]].tolist()
        sparse_dict = {k: v for k, v in zip(sparse_indices, sparse_data)}
        sparse.append(sparse_dict)

    return {
        "dense": [dense.tolist() for dense in dense_obj],
        "sparse": sparse
    }

