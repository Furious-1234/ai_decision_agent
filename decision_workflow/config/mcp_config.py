import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)

@dataclass
class McpConfig:
    api_key: str
    mcp_base_url: str

mcp_config = McpConfig (
    api_key=os.getenv("OPENAI_API_KEY"),
    mcp_base_url=os.getenv("MCP_DASHSCOPE_BASE_URL"),
)