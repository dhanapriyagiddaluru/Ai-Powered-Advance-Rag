import json
import os
from llama_index.core import Document as LlamaDocument, VectorStoreIndex, StorageContext
from llama_index.core.settings import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from core.config import settings
from core.logger import get_logger
from data.loader import DocumentLoader
from data.chunker import WordBoundaryChunker
from vectorstore.store import get_vector_store

logger = get_logger(__name__)

def main():
    logger.info("Loading documents...")
    loader = DocumentLoader(settings.DATA_DIR)
    documents = loader.load_documents()

    if not documents:
        logger.warning(f"No documents found in {settings.DATA_DIR} folder.")
        return

    logger.info(f"Loaded {len(documents)} document(s).")

    logger.info("Creating chunks...")
    chunker = WordBoundaryChunker(chunk_size=settings.MAX_CHARS_PER_CHUNK, overlap=150)
    chunks = chunker.create_chunks(documents)
    logger.info(f"Created {len(chunks)} chunks.")

    # Save chunks for fallback / generator original logic
    os.makedirs(settings.STORAGE_DIR, exist_ok=True)
    with open(settings.CHUNKS_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4)
    logger.info(f"Saved {len(chunks)} chunks to {settings.CHUNKS_FILE}")

    # Prepare LlamaIndex Documents
    llama_docs = []
    for c in chunks:
        metadata = {"filename": c.get("filename", ""), "chunk_id": c.get("chunk_id", 0)}
        llama_docs.append(LlamaDocument(text=c["text"], metadata=metadata))

    logger.info("Configuring LlamaIndex embedding model...")
    Settings.embed_model = HuggingFaceEmbedding(model_name=settings.EMBEDDER_MODEL)
    
    logger.info("Connecting to Qdrant...")
    vector_store = get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    logger.info("Ingesting chunks into Qdrant Hybrid Search (Dense + Sparse)...")
    # LlamaIndex will automatically compute sparse vectors via fastembed due to enable_hybrid=True on QdrantVectorStore
    index = VectorStoreIndex.from_documents(
        llama_docs,
        storage_context=storage_context,
        show_progress=True
    )

    logger.info("Ingestion completed successfully.")

if __name__ == "__main__":
    main()