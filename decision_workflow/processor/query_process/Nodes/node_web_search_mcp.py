import asyncio
import json

from agents.mcp import MCPServerStreamableHttp

from config.mcp_config import mcp_config
from query_process.base import NodeBase, T
from query_process.state import QueryGraphState
from decision_workflow.processor.query_process.logger import logger


class NodeWebSearchMcp(NodeBase):

    name = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> T:
        """
        通过MCP模型上下文协议远程调用外部搜索工具, 阿里云百炼的MCP搜索服务：bailian_web_search
        """
        logger.info(f"--- {self.name} 节点调试 ---")

        # 获取参数
        rewritten_query = state.get("rewritten_query")
        # 创建事件循环，启动任务调用协程函数
        results = asyncio.run(self._mcp_call(rewritten_query))
        # 调用MCP搜索服务返回的结果
        docs = []
        # 3、对返回结果解析处理
        if results:
            # 获取返回的json字符串
            json_str = results.content[0].text
            # 转换为dict字典对象
            json_obj = json.loads(json_str)
            # 获取结果
            pages = json_obj.get("pages", [])
            for page in pages:
                snippet = page.get("snippet", "")
                title = page.get("title", "")
                url = page.get("url", "")
                if not snippet:
                    continue
                docs.append({"snippet": snippet, "title": title, "url": url})

        return {"web_search_docs": docs}

    async def _mcp_call(self, rewritten_query):
        mcp_search = None
        try:
            """调用mcp服务，获取网络搜索结果"""
            mcp_search = MCPServerStreamableHttp(
                name= "Streamable HTTP Python Server",
                params={
                    "url": mcp_config.mcp_base_url,
                    "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},   # API密钥
                    "timeout": 10,
                },
                cache_tools_list=True, # 缓存工具列表
                max_retry_attempts=3  # 最大重试次数
            )
            # 建立连接
            await mcp_search.connect()
            # 调用MCP搜索服务
            results = await mcp_search.call_tool(
                tool_name="bailian_web_search",
                arguments={"query": rewritten_query, "count": 3}
            )
        except Exception as e:
            logger.error(f"MCP搜索服务调用异常：{e}")
            return None
        finally:
            # 关闭连接
            await mcp_search.cleanup()
        return results


if __name__ == "__main__":
    node = NodeWebSearchMcp()
    state = {"rewritten_query": "HAK 180 烫金机是什么？"}
    result = node(state)
    logger.info(json.dumps(result, indent=4, ensure_ascii=False))
