from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from core.config import settings
from core.logger import get_logger
import os

logger = get_logger(__name__)

# os.environ["HF_HUB_OFFLINE"] = "1"
# os.environ["TRANSFORMERS_OFFLINE"] = "1"

def get_vector_store() -> QdrantVectorStore:
    if settings.QDRANT_URL == "local":
        logger.info("Using local in-memory/file Qdrant database")
        client = QdrantClient(path="./qdrant_data")
    else:
        logger.info(f"Connecting to Qdrant at {settings.QDRANT_URL}")
        client = QdrantClient(url=settings.QDRANT_URL)
    
    collection_name = "rag_collection"
    
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        enable_hybrid=True,
    )
    
    return vector_store
