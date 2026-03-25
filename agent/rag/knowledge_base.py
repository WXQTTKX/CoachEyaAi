import os
import glob
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from agent.llm import llm_config


class KnowledgeBase:
    def __init__(self, knowledge_base_path: str = "./agent/knowledge", vector_db_path: str = "./agent/rag/vector_db"):
        self.knowledge_base_path = knowledge_base_path
        self.vector_db_path = vector_db_path
        self.embeddings = llm_config.get_embeddings()
        self.vector_store = None
        
        # 创建知识库目录
        os.makedirs(self.knowledge_base_path, exist_ok=True)
        os.makedirs(self.vector_db_path, exist_ok=True)
    
    def load_documents(self):
        """加载知识库文档"""
        documents = []
        
        # 加载文本文件
        for file_path in glob.glob(os.path.join(self.knowledge_base_path, "*.txt")):
            try:
                loader = TextLoader(file_path, encoding='utf-8')
                documents.extend(loader.load())
            except Exception as e:
                print(f"Error loading document {file_path}: {e}")
        
        return documents
    
    def split_documents(self, documents):
        """分割文档为文本块"""
        try:
            from langchain.text_splitter import SemanticChunker
            from langchain_community.embeddings import HuggingFaceEmbeddings
            
            # 使用轻量级嵌入模型进行语义分块
            embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            text_splitter = SemanticChunker(embedding)
            return text_splitter.split_documents(documents)
        except ImportError:
            # 回退到原始分块方法
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=100
            )
            return text_splitter.split_documents(documents)
    
    def build_vector_db(self):
        """构建向量数据库"""
        documents = self.load_documents()
        if not documents:
            print("No documents found in knowledge base")
            return
        
        chunks = self.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks")
        
        # 创建向量数据库（使用内存模式）
        try:
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.vector_db_path
            )
            print(f"Vector database built successfully at {self.vector_db_path}")
        except Exception as e:
            print(f"Error building vector database: {e}")
            # 尝试使用内存模式
            print("Trying with in-memory mode...")
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings
            )
            print("Vector database built successfully in memory")
    
    def get_vector_store(self):
        """获取向量存储实例"""
        if self.vector_store is None:
            try:
                self.vector_store = Chroma(
                    persist_directory=self.vector_db_path,
                    embedding_function=self.embeddings
                )
            except Exception as e:
                print(f"Error loading vector database: {e}")
                # 返回空的内存存储
                self.vector_store = Chroma(
                    embedding_function=self.embeddings
                )
        return self.vector_store


# 全局实例
knowledge_base = KnowledgeBase()
