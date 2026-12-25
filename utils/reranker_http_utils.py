import dashscope
from dotenv import load_dotenv
from config.reranker_config import reranker_config
# 加载 .env 文件中的环境变量（如果 API Key 存在 .env 里的话）
load_dotenv()
def rerank_documents(query: str, documents: list[str]) -> list[float]:
    """
    调用 DashScope 的重排序模型（Rerank），对候选文档进行精准打分。
    :param query: 用户查询语句
    :param documents: 待打分的候选文档列表（通常是粗排召回的结果）
    :return: 与 documents 顺序一一对应的相关性分数列表（浮点数）
    """
    # 设置 DashScope 的全局 API Key（从配置文件读取）
    dashscope.api_key = reranker_config.text_rerank_api_key
    # 调用 TextReRank（文本重排序）模型
    response = dashscope.TextReRank.call(
        model=reranker_config.text_rerank_model,  # 指定使用的 Rerank 模型（如 qwen3-rerank）
        query=query,  # 传入用户问题
        documents=documents,  # 传入待比对的文档列表
        top_n=len(documents),  # 关键：要求返回所有文档的分数，而不是只返回前 N 个（为了后续做断崖检测）
        return_documents=False,  # 节省网络带宽：不需要返回文档原文，我们只要分数
        instruct=reranker_config.text_rerank_instruct,  # 附加指令（例如针对特定业务场景微调打分行为）
    )
    # 获取 HTTP 请求的状态码
    status_code = response.get("status_code")
    # 容错处理：如果状态码不是 200，说明调用失败，直接抛出异常中断流程
    if status_code != 200:
        message = response.get("message")
        raise RuntimeError(f"DashScope rerank 调用失败: {message}")
    # 提取 API 返回的结果列表（通常包含 index 和 relevance_score）
    results = response.output.get("results", [])
    # 初始化一个与输入 documents 等长的得分数组，默认全为 0.0
    # 目的：为了在后续排序或过滤时，分数列表和文档列表的索引能完美对齐
    scores = [0.0] * len(documents)
    # 遍历 API 返回的结果，将分数填入对应的位置
    for item in results:
        index = item.get("index")  # 原始文档在输入列表中的索引
        score = item.get("relevance_score")  # 模型打出的相关性分数
        # 注意：API 返回的 index 可能是字符串，这里强转为 int 确保安全
        # 将分数赋值到对应位置，确保 scores[i] 永远是 documents[i] 的分数
        scores[int(index)] = float(score)
    return scores