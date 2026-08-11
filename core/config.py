import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    TOP_K = int(os.getenv("TOP_K", 2))
    MAX_CHARS_PER_CHUNK = int(os.getenv("MAX_CHARS_PER_CHUNK", 350))

    STORAGE_DIR = "storage"
    DATA_DIR = "data/docs"
    CHUNKS_FILE = os.path.join(STORAGE_DIR, "chunks.json")
    EMBEDDINGS_FILE = os.path.join(STORAGE_DIR, "embeddings.npy")
    EMBEDDER_MODEL = "all-MiniLM-L6-v2"

    QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
    MYSQL_URL = os.getenv("MYSQL_URL", "mysql+mysqlconnector://root:root@localhost:3306/ragdb")
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

settings = Settings()
