import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

_llm_client = None

def get_llm_client():

    global _llm_client
    if _llm_client is not None:
        return _llm_client
    _llm_client = init_chat_model(
        model=os.getenv("LLM_DEFAULT_MODEL"),
        model_provider="openai",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url = os.getenv("OPENAI_API_BASE"),
    )
    return _llm_client
