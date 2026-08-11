from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class QueryRequest(BaseModel):
    session_id: str = Field(default="default_session", description="Unique session ID for chat history.")
    question: str = Field(..., description="The user's question to the RAG system", example="What is the candidate's match score?")
    
class SourceItem(BaseModel):
    filename: str
    chunk_id: Any
    score: float
    preview: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceItem]

class HealthResponse(BaseModel):
    status: str = "healthy"

class IngestResponse(BaseModel):
    message: str
    chunks_created: int
