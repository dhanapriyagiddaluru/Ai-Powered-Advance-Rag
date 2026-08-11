import os
from typing import List, Dict, Optional
from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.core.settings import Settings
from llama_index.core.query_engine import SubQuestionQueryEngine, RetrieverQueryEngine
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.langchain import LangChainLLM
# Use SentenceTransformerRerank which is standard in LlamaIndex
from llama_index.core.postprocessor import SentenceTransformerRerank

from vectorstore.store import get_vector_store
from core.config import settings
from core.logger import get_logger
from models.llm import get_llm

logger = get_logger(__name__)

class Retriever:
    def __init__(self):
        # Configure LlamaIndex global settings
        logger.info("Configuring LlamaIndex settings...")
        self.embed_model = HuggingFaceEmbedding(model_name=settings.EMBEDDER_MODEL)
        Settings.embed_model = self.embed_model
        
        # Use existing LangChain LLM wrapped for LlamaIndex
        self.langchain_llm = get_llm()
        self.llm = LangChainLLM(llm=self.langchain_llm)
        Settings.llm = self.llm
        
        self.qdrant_store = get_vector_store()
        
        # Initialize Reranker
        logger.info("Initializing SentenceTransformer Reranker...")
        self.reranker = SentenceTransformerRerank(
            model="cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=settings.TOP_K
        )
        
        # Build Index from Vector Store
        try:
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=self.qdrant_store,
                embed_model=self.embed_model
            )
            
            # Setup base hybrid retriever
            self.base_retriever = self.index.as_retriever(
                vector_store_query_mode=VectorStoreQueryMode.HYBRID,
                similarity_top_k=settings.TOP_K * 2,
                alpha=0.5 # 0.5 weights dense and sparse equally
            )
            
            # Query Engine with Reranking
            self.base_query_engine = RetrieverQueryEngine.from_args(
                retriever=self.base_retriever,
                node_postprocessors=[self.reranker],
                llm=self.llm
            )
            
            # Advanced: Query Rewriting (HyDE)
            self.hyde_transform = HyDEQueryTransform(include_original=True)
            self.hyde_query_engine = TransformQueryEngine(
                self.base_query_engine, self.hyde_transform
            )
            
            # Advanced: SubQuestionQueryEngine for Decomposition
            query_engine_tool = QueryEngineTool(
                query_engine=self.hyde_query_engine,
                metadata=ToolMetadata(
                    name="recruitment_documents",
                    description="Useful for answering questions about candidate resumes and job descriptions."
                ),
            )
            
            question_gen = LLMQuestionGenerator.from_defaults(llm=self.llm)
            self.sub_question_engine = SubQuestionQueryEngine.from_defaults(
                query_engine_tools=[query_engine_tool],
                question_gen=question_gen,
                llm=self.llm
            )
            
        except Exception as e:
            logger.exception(f"Failed to initialize retriever components: {e}")
            self.index = None

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict]:
        """Returns the retrieved chunks after hybrid search and reranking."""
        if not self.index:
            return []
            
        logger.info(f"Retrieving context for query: {query}")
        
        # Apply HyDE Query Transformation
        try:
            from llama_index.core.indices.query.query_transform.base import StepDecomposeQueryTransform
            query_bundle = self.hyde_transform.run(query)
            transformed_query = query_bundle.custom_embedding_strs[0] if query_bundle.custom_embedding_strs else query
            logger.info(f"HyDE Transformed Query: {transformed_query}")
        except Exception as e:
            logger.warning(f"HyDE transformation failed, using original query: {e}")
            transformed_query = query
        
        # We manually retrieve and rerank to get the context chunks for the generator
        nodes = self.base_retriever.retrieve(transformed_query)
        reranked_nodes = self.reranker.postprocess_nodes(nodes, query_str=query)
        
        results = []
        for node in reranked_nodes[:top_k]:
            results.append({
                "text": node.node.text,
                "filename": node.node.metadata.get("filename", ""),
                "chunk_id": node.node.metadata.get("chunk_id", 0),
                "score": node.score
            })
            
        return results

    def query(self, query_str: str) -> str:
        """Fully execute query using SubQuestionQueryEngine and HyDE."""
        if not self.index:
            return "Index not initialized."
        logger.info(f"Executing advanced query decomposition for: {query_str}")
        response = self.sub_question_engine.query(query_str)
        return str(response)

