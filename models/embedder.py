import os
from typing import List
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer
from core.config import settings
from core.logger import get_logger
from core.interfaces import BaseEmbedder

logger = get_logger(__name__)

class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self):
        try:
            self.model = SentenceTransformer(
                settings.EMBEDDER_MODEL,
                local_files_only=True
            )
            logger.info(f"Loaded embedder model: {settings.EMBEDDER_MODEL}")
        except Exception as e:
            logger.error(f"Failed to load embedder model: {e}")
            raise e

    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([])
            
        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return embeddings
        except Exception as e:
            logger.error(f"Failed to create embeddings: {e}")
            return np.array([])
