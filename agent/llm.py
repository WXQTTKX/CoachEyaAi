import os
from dotenv import load_dotenv
from langchain_community.llms import Tongyi
from langchain_community.embeddings import DashScopeEmbeddings

# 加载环境变量
load_dotenv()


class LLMConfig:
    def __init__(self):
        self.dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
        self.model_name = os.getenv("QWEN_MODEL_NAME")
        self.embedding_model = os.getenv("QWEN_EMBEDDING_MODEL")
        
        if not self.dashscope_api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set in .env file")
    
    def get_llm(self):
        """获取通义千问 LLM 实例"""
        return Tongyi(
            model=self.model_name,
            dashscope_api_key=self.dashscope_api_key
        )
    
    def get_embeddings(self):
        """获取通义千问 Embedding 实例"""
        return DashScopeEmbeddings(
            model=self.embedding_model,
            dashscope_api_key=self.dashscope_api_key
        )


# 全局实例
llm_config = LLMConfig()
