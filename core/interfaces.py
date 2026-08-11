from abc import ABC, abstractmethod
from typing import List, Dict
import numpy as np

class BaseExtractor(ABC):
    @abstractmethod
    def extract(self, file_path: str) -> str:
        pass

class BaseChunker(ABC):
    @abstractmethod
    def create_chunks(self, documents: List[Dict]) -> List[Dict]:
        pass

class BaseEmbedder(ABC):
    @abstractmethod
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        pass

class BaseVectorStore(ABC):
    @abstractmethod
    def save(self, chunks: List[Dict], embeddings: np.ndarray) -> None:
        pass

    @abstractmethod
    def load(self) -> None:
        pass

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        pass

    @property
    @abstractmethod
    def chunks(self) -> List[Dict]:
        pass
