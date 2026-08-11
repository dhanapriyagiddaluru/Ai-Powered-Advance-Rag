import os
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.globals import set_llm_cache
from langchain_community.cache import RedisCache
from redis import Redis
from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)

# Initialize Redis Cache
try:
    if settings.REDIS_URL:
        redis_client = Redis.from_url(settings.REDIS_URL)
        set_llm_cache(RedisCache(redis_=redis_client))
        logger.info("Redis semantic caching initialized.")
    else:
        logger.info("REDIS_URL is empty. Running without Redis cache.")
except Exception as e:
    logger.warning(f"Failed to initialize Redis cache: {e}. Running without cache.")

def get_llm() -> BaseChatModel:
    if settings.LLM_PROVIDER == "ollama":
        logger.info(f"Using Ollama LLM with model {settings.OLLAMA_MODEL}")
        return ChatOllama(
            base_url=settings.OLLAMA_URL,
            model=settings.OLLAMA_MODEL,
            temperature=0.1
        )
    elif settings.LLM_PROVIDER == "gemini":
        logger.info("Using Gemini LLM with model gemini-1.5-flash")
        if not settings.GEMINI_API_KEY:
            logger.error("GEMINI_API_KEY not set in .env")
            raise ValueError("GEMINI_API_KEY not set in .env")
            
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0.1
        )
    else:
        logger.error(f"Invalid LLM provider: {settings.LLM_PROVIDER}")
        raise ValueError(f"Invalid LLM provider: {settings.LLM_PROVIDER}")
