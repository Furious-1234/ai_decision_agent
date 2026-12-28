import operator
from typing import TypedDict, List, Annotated


class QueryGraphState(TypedDict):
    """
    查询流程图状态（LangGraph State）
    该 TypedDict 定义了整条查询流水线（Graph）在节点之间流转的共享状态。
    每个节点（检索 / 融合 / 重排 / 生成）都会读取自己需要的字段，
    并将新产生的数据写回同一份状态对象，从而实现节点间的数据传递。
    数据大致可分为四大类：
        1. 标识信息（session_id / message_id）
        2. 检索阶段的中间产物（各召回通路的原始切片）
        3. 排序阶段的中间产物（融合 + 重排结果）
        4. 生成阶段所需的输入输出（prompt / answer）
    """
    # ============ 一、会话标识 ============
    session_id: str  # 当前会话 ID，用于串联同一会话下的多条消息
    message_id: str  # 当前消息 ID，用于定位/追踪单次问答
    # ============ 二、输入 ============
    original_query: str # 用户原始问题（未经任何改写的原始输入）
    # ============ 三、检索阶段中间数据 ============
    embedding_chunks: list  # 普通向量检索（embedding 检索）返回的切片列表
    hyde_embedding_chunks: list  # HyDE 策略下：由假设性答案生成的向量检索结果
    web_search_docs: list  # 网络搜索（联网检索）返回的文档列表
    # ============ 四、排序阶段数据 ============
    rrf_chunks: list  # 多路召回结果经 RRF（Reciprocal Rank Fusion）融合排序后的切片
    reranked_docs: list  # 融合后再经精排模型重排得到的最终 Top-K 文档
    # ============ 五、生成阶段数据 ============
    prompt: str  # 由上下文 + 用户问题组装好的最终 Prompt
    answer: str  # 大模型基于 Prompt 生成的最终答案
    sources: list  # 最终答案引用的资料列表，供 API 和前端展示
    # ============ 六、辅助信息 ============
    item_names: List[str]  # 从用户问题中抽取出的商品名称列表（用于召回/过滤）
    rewritten_query: str  # 经过查询改写（如指代消解、扩展）后的问题
    history: list  # 历史对话记录，用于多轮上下文理解
    is_stream: bool  # 是否以流式方式输出答案（影响下游节点的返回方式）
