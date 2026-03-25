# agent/rag/retriever.py

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from agent.llm import llm_config
from agent.rag.knowledge_base import knowledge_base


class KnowledgeRetriever:
    def __init__(self):
        self.llm = llm_config.get_llm()
        self.vector_store = knowledge_base.get_vector_store()

    def get_retriever(self, k: int = 4):
        """获取检索器实例"""
        try:
            from langchain.retrievers import BM25Retriever, EnsembleRetriever
            from langchain_community.document_loaders import TextLoader
            import glob
            import os
            
            # 获取知识库文档
            documents = []
            knowledge_base_path = "./agent/knowledge"
            for file_path in glob.glob(os.path.join(knowledge_base_path, "*.txt")):
                try:
                    loader = TextLoader(file_path, encoding='utf-8')
                    documents.extend(loader.load())
                except Exception as e:
                    print(f"Error loading document {file_path}: {e}")
            
            # 创建向量检索器
            vector_retriever = self.vector_store.as_retriever(
                search_kwargs={"k": k}
            )
            
            # 创建 BM25 检索器
            if documents:
                bm25_retriever = BM25Retriever.from_documents(documents)
                bm25_retriever.k = k
                
                # 创建混合检索器
                ensemble_retriever = EnsembleRetriever(
                    retrievers=[vector_retriever, bm25_retriever],
                    weights=[0.7, 0.3]  # 向量检索权重更高
                )
                return ensemble_retriever
            else:
                return vector_retriever
        except ImportError:
            # 回退到原始检索器
            return self.vector_store.as_retriever(
                search_kwargs={"k": k}
            )

    def retrieve_relevant_knowledge(self, query: str, k: int = 4) -> list:
        """检索与查询相关的知识"""
        retriever = self.get_retriever(k=k)

        # 直接检索
        docs = retriever.invoke(query)

        # 提取相关文档内容
        relevant_docs = []
        for doc in docs:
            relevant_docs.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown")
            })

        return relevant_docs

    def get_knowledge_context(self, query: str, k: int = 4) -> str:
        """获取知识上下文，用于注入到 prompt 中"""
        relevant_docs = self.retrieve_relevant_knowledge(query, k=k)

        context = "\n\n".join([doc["content"] for doc in relevant_docs])
        return context

    def create_rag_chain(self):
        """创建完整的 RAG 链"""
        retriever = self.get_retriever()

        # 提示模板
        prompt = ChatPromptTemplate.from_template("""
        你是一个专业的健身教练助手。请基于以下上下文信息回答用户的问题。

        上下文信息：
        {context}

        用户问题：{question}

        请提供专业、准确的回答。如果上下文中没有相关信息，请说明你不知道。
        """)

        # 构建 RAG 链
        rag_chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | self.llm
                | StrOutputParser()
        )

        return rag_chain

    def query(self, question: str) -> str:
        """使用 RAG 回答用户问题"""
        rag_chain = self.create_rag_chain()
        return rag_chain.invoke(question)


# 全局实例
knowledge_retriever = KnowledgeRetriever()