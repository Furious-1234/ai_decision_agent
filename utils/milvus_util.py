from pymilvus import MilvusClient, WeightedRanker, AnnSearchRequest
from decision_workflow.config.milvus_config import milvus_configuration
from decision_workflow.processor.query_process.logger import logger




# 单例的 Milvus 客户端对象
_milvus_client: MilvusClient = None
def init_milvus_client():
    global _milvus_client
    # 如果客户端已经初始化，则返回
    if _milvus_client is not None:
        return _milvus_client
    # 客户端对象不存在，就创建并返回
    _milvus_client = MilvusClient(uri=milvus_configuration.milvus_url)
    return _milvus_client

def create_hybrid_search_requests(
        dense_vector, sparse_vector, dense_params=None, sparse_params=None, expr=None,limit=5):
    """
    构建Milvus混合搜索请求对象
    分别创建稠密/稀疏向量的搜索请求，用于后续混合搜索融合
    :param dense_vector: 文本生成的稠密向量
    :param sparse_vector: 文本生成的稀疏向量
    :param dense_params: 稠密向量搜索参数，默认使用余弦相似度
    :param sparse_params: 稀疏向量搜索参数，默认使用内积相似度
    :param expr: 搜索过滤表达式，用于精准筛选数据
    :param limit: 单向量搜索返回结果数量，默认5
    :return: 搜索请求列表，包含[dense_req, sparse_req]
    """
    # 稠密向量默认搜索参数：余弦相似度（COSINE），适配BGE-M3稠密向量
    if dense_params is None:
        dense_params = {"metric_type": "COSINE"}
    # 稀疏向量默认搜索参数：内积（IP），适配BGE-M3稀疏向量
    if sparse_params is None:
        sparse_params = {"metric_type": "IP"}
    # 构建稠密向量搜索请求，关联Milvus的dense_vector字段 近似最近邻（ANN）检索请求的核心类
    # AnnSearchRequest：Milvus 用于 ANN 向量检索的请求结构体
    dense_req = AnnSearchRequest(
        data=[dense_vector],  # 待检索向量列表，传入单条查询稠密向量，外层数组支持批量检索
        anns_field="dense_vector",  # 指定在集合中用于向量检索的字段名（稠密向量字段）
        param=dense_params,  # 向量检索参数
        expr=expr,  # 标量过滤表达式，在向量检索前先过滤满足条件的实体（如按item_name过滤）
        limit=limit  # 本次稠密检索返回的候选结果条数
    )
    # 构建稀疏向量搜索请求，关联Milvus的sparse_vector字段
    sparse_req = AnnSearchRequest(
        data=[sparse_vector],
        anns_field="sparse_vector",
        param=sparse_params,
        expr=expr,
        limit=limit
    )
    return [dense_req, sparse_req]
def hybrid_search(client, collection_name, reqs, ranker_weights=(0.5, 0.5), norm_score=True, limit=5,
                  output_fields=None, search_params=None):
    """
    执行Milvus稠密+稀疏向量混合搜索
    基于WeightedRanker实现双向量搜索结果加权融合，提升检索准确性
    :param client: MilvusClient实例
    :param collection_name: 集合名称
    :param reqs: 搜索请求列表，固定为[dense_req, sparse_req]
    :param ranker_weights: 加权融合权重，默认(0.5,0.5)，依次对应稠密/稀疏向量
    :param norm_score: 是否归一化评分后再融合，避免评分量级差异导致权重失效
    :param limit: 混合搜索最终返回结果数量，默认5
    :param output_fields: 需要返回的字段列表，默认返回item_name
    :param search_params: 搜索参数，如ef/topk等，默认None
    :return: 混合搜索结果列表，搜索失败返回None
    """
    try:
        # 初始化加权排名器：按权重融合稠密/稀疏向量的搜索结果
        # norm_score=True：先将两个向量评分归一化到0~1区间，再加权计算，避免一个得分特别大、另一个特别小导致权重失效。
        # 版本：V2.4
        rerank = WeightedRanker(ranker_weights[0], ranker_weights[1], norm_score=norm_score)
        # 默认返回字段：文档标识字段
        if output_fields is None:
            output_fields = ["item_name"]
        # 执行Milvus混合检索（Hybrid Search）：融合稠密+稀疏向量，同时对稠密、稀疏向量多路检索结果按权重重新融合打分并排序
        res = client.hybrid_search(
            collection_name=collection_name,  # 目标向量集合名称
            reqs=reqs,  # 检索请求列表，存放多个AnnSearchRequest/SparseAnnSearchRequest（稠密+稀疏检索请求）
            ranker=rerank,  # 融合打分器配置，如RRF、WeightedRanker，用来合并多路召回结果
            limit=limit,  # 混合检索最终返回的top候选数量
            output_fields=output_fields,  # 指定检索后需要额外返回的标量字段（如content、item_name、title等元数据）
            search_params=search_params  # 检索全局参数，用于设置是否开启一致性、超时等配置
        )
        logger.info(f"Milvus混合搜索完成，集合[{collection_name}]共检索到{len(res[0])}条结果")
        return res
    except Exception as e:
        logger.error(f"Milvus混合搜索执行失败，集合[{collection_name}]：{str(e)}", exc_info=True)
        return None




