import json

from decision_workflow.config.milvus_config import milvus_configuration
from prompts.rewritten_query_prompt import ITEM_NAME_EXTRACT_TEMPLATE, ITEM_NAME_EXTRACT_SYSTEM_PROMPT
from query_process.base import NodeBase, T
from decision_workflow.processor.query_process.logger import logger
from query_process.state import QueryGraphState
from utils.embedding_util import generate_embedding
from utils.llm_util import get_llm_client
from utils.milvus_util import init_milvus_client, create_hybrid_search_requests, hybrid_search
from utils.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names


class NodeItemNameConfirm(NodeBase):
    name = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> T:
        logger.info(f"--- {self.name} 节点调试 ---")
        # 步骤1：校验参数
        session_id, original_query = self._step1_validate_params(state)

        # 步骤2: 获取历史记录
        history = get_recent_messages(session_id)
        logger.info(f"步骤2：获取历史记录, 共{len(history)}条")
        state["history"] = history

        # 步骤3：用户初始消息保存
        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"步骤3：用户消息已初始保存, ID: {message_id}")

        # 步骤4：提取信息
        extract_res = self._step_4_extract_info(original_query, history)
        item_names = extract_res.get("item_names")
        rewritten_query = extract_res.get("rewritten_query", original_query)
        # 更新状态
        state["rewritten_query"] = rewritten_query
        state["item_names"] = item_names  # ["",""]

        # 如果有提取到商品名，进行搜索和对齐
        align_result = {}
        if len(item_names) > 0:
            # 5. 混合向量检索
            query_results = self._step_5_vectorize_and_query(item_names)
            logger.info(f"步骤5：混合向量检索, 共{len(query_results)}条")
            # 6. 评分结果对齐
            align_result = self._step_6_align_item_names(query_results)
        else:
            logger.info("Node: 未提取到商品名，跳过向量检索")
        # 7. 检查确认状态
        self._step_7_check_confirmation(state, align_result, history)

        # 8. 写入最终历史
        self._step_8_write_history(state, session_id, rewritten_query, message_id)
        return state

    def _step1_validate_params(self, state):
        session_id = state.get("session_id")
        original_query = state.get("original_query")
        if not session_id:
            raise ValueError("session_id 不能为空")
        if not original_query:
            raise ValueError("original_query 不能为空")
        return session_id, original_query

    def _step_4_extract_info(self, original_query, history):

        # 1. 获取LLM客户端
        llm_client = get_llm_client()
        # 2、构造历史对话文本，拼接为"角色: 内容"的格式，供LLM做上下文理解
        history_text = "\n".join([f"{msg['role']}: {msg['text']}" for msg in history])
        # 3.处理和动态拼接提示词
        prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(history_text=history_text, query=original_query)
        # 4. 调用LLM生成回复
        resp = llm_client.invoke([
            {"role": "system", "content": ITEM_NAME_EXTRACT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]

        )
        # 5. 解析LLM生成的回复
        content = resp.content
        result = json.loads(content)

        # 6. 返回结果判断，容错处理
        if "item_names" not in result:
            result["item_names"] = []

        if "rewritten_query" not in result:
            result["rewritten_query"] = original_query

        return result

    def _step_5_vectorize_and_query(self, item_names):
        # 1、初始化最终返回结果列表，存储每个商品名的向量化查询结果
        results = []
        # 2、获取Milvus向量数据库的客户端连接对象
        client = init_milvus_client()
        # 3、校验Milvus客户端连接是否成功，失败则记录错误日志并返回空结果
        if not client:
            logger.error("连接 Milvus 失败")
            return results
        # 4、从环境变量中获取Milvus中存储商品名称向量的集合名（表名）
        collection_name = milvus_configuration.item_name_collection  # kb_item_names_v1
        # 5. 对传入的提取后的产品名称，批量生成稠密以及稀疏向量
        embeddings = generate_embedding(item_names)

        # 6. 遍历每一个产品名称，逐个执行向量搜索
        for i in range(len(item_names)):
            # 获取每一个产品名称对应的稠密、稀疏向量
            dense_vector = embeddings.get("dense")[i]
            sparse_vector = embeddings.get("sparse")[i]
            # 调用工具类：获取稠密向量、稀疏向量搜索请求对象
            reqs = create_hybrid_search_requests(dense_vector=dense_vector, sparse_vector=sparse_vector)
            # 执行begm3混合向量搜索，获取匹配结果和评分
            # 稠密向量/稀疏向量搜索结果权重配置：0.8/0.2
            search_res = hybrid_search(
                client=client,
                collection_name=collection_name,
                reqs=reqs,
                ranker_weights=(0.8, 0.2),
                output_fields=["item_name"]
            )
            print(search_res)
            # 混合向量搜索的结果: 包含商品名称、对应的得分
            matches = []
            if search_res and len(search_res) > 0:
                # 遍历搜索结果
                # hit = {'pk': 470108866710305089, 'distance': 0.7869527339935303, 'entity': {'item_name': 'HAK180烫金机'}}
                for hit in search_res[0]:
                    matches.append({
                        "item_name": hit.get("entity", {}).get("item_name"),  # milvus数据库中的查询标准商品名称
                        "score": hit.get("distance", 0.0)  # 0-1之间的相似度得分
                    })
            # 构造返回结果
            results.append({
                "extracted_name": item_names[i],
                "matches": matches
            })
        # 返回提取的商品名称以及对应的搜索结果
        return results

    def _step_6_align_item_names(self, query_results):
        # 1、初始化确认商品名列表（符合高置信度规则的商品名）
        confirmed_item_names: list[str] = []
        # 2、初始化候选商品名列表（低置信度，需用户确认的商品名）
        options: list[str] = []

        # query_results 就是上一步产品名称混合向量搜索的结果及评分,例如：
        # query_results = [{"extracted_name:"", "matches":[{"item_name: "HAK180烫金机", "score": 0.98}]}]

        for res in query_results:
            extracted_name = res.get("extracted_name", "").strip()
            matches = res.get("matches", [])
            # 如果没有匹配结果，则跳过当前商品名
            if not matches:
                continue

            # 筛选高置信度匹配结果：评分>0.85
            high = [m for m in matches if m.get("score", 0.0) > 0.85]
            # 规则a：所有评分高于0.85的都可以直接确认
            if len(high) > 0:
                for m in high:
                    confirmed_item_names.append(m.get("item_name"))
                continue  # 跳出，后面中置信度结果匹配不处理

            # 筛选中置信度匹配结果：评分≥0.6（仅高置信度为空时生效）
            mid = [m for m in matches if m.get("score", 0) >= 0.6]
            # 规则b：所有评分高于0.6的前5个可以作为候选商品名，等待用户确认
            if len(mid) > 0:
                for m in mid[:5]:
                    options.append(m.get("item_name"))

            # 规则c: 无0.6分及以上结果 → 不做任何操作，确认+候选列表均为空

        return {
            "confirmed_item_names": list(set(confirmed_item_names)),  # 去重
            "options": list(set(options))
        }

    def _step_7_check_confirmation(self, state, align_result, history):
        # 从对齐结果中提取确认商品名列表和候选商品名列表，无则空列表
        confirmed = align_result.get("confirmed_item_names", [])
        options = align_result.get("options", [])

        # 分支A：有确认的商品名（高置信度，无需用户确认， 没有答案）
        if confirmed:
            # 收集历史消息中未关联商品名的消息ID（需批量更新关联）
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):  # 仅更新item_names为空的历史消息
                    mid = msg.get("_id")  # 提取消息唯一ID
                    if mid:
                        ids_to_update.append(str(mid))  # 转为字符串，避免ID格式问题

            if ids_to_update:
                # 批量更新mongo中历史对话中的商品名称
                update_message_item_names(ids_to_update, confirmed)
                # 更新会话状态: 设置商品名称，不设置答案
            state["item_names"] = confirmed
            state["answer"] = ""
            return state

        # 分支B：无确认商品名，但有候选商品名（中置信度，需用户明确）
        if options:
            # 候选商品名拼接为字符串（取前3个，避免过长），格式："商品1、商品2、商品3"
            options_str = "、".join(options[:3])
            # 构造向用户确认的提示语
            answer = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
            # 更新会话状态：设置确认提示语、清空商品名列表
            state["answer"] = answer
            state["item_names"] = []
            return state

        # 分支C：无确认商品名，且无候选商品名（无匹配结果，需用户重新提供）
        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        state["item_names"] = []
        return state

    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        # 若会话状态中有答案，就添加一条数据
        if state.get("answer"):
            save_chat_message(
                session_id=session_id,
                role="assistant",
                text=state.get("answer", ""),
                rewritten_query=rewritten_query,
                item_names=state.get("item_names", []),
                message_id=message_id
            )

        # 更新本次会话
        save_chat_message(
            session_id=session_id,
            role="user",
            text=state.get("original_query"),
            rewritten_query=rewritten_query,
            item_names=state.get("item_names", []),
            message_id=message_id
        )


if __name__ == "__main__":
    # 创建节点对象
    node = NodeItemNameConfirm()
    # 构造state状态，输入数据
    state = {
        "original_query": "HAK180烫金机是什么？", "session_id": "test_session_id"
    }
    # 调用节点__call__方法，执行业务处理; 返回dict字典
    result = node(state)
    # dict字典转json
    json_str = json.dumps(result, indent=4, ensure_ascii=False, default=str)
    # 输出节点运行结果
    logger.info(json_str)
