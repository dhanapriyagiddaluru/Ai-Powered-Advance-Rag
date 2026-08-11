import json
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from api.schemas import QueryRequest, QueryResponse, HealthResponse, IngestResponse
from core.config import settings
from vectorstore.store import get_vector_store
from models.llm import get_llm
from models.memory import get_chat_history
from services.retriever import Retriever
from services.generator import AnswerGenerator
from utils.skills import analyze_skills

app = FastAPI(title="Smart Recruitment RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize global components
llm = get_llm()
retriever = None  # Lazy-initialized on first use
generator = AnswerGenerator(llm)

def get_retriever():
    global retriever
    if retriever is None:
        retriever = Retriever()
    return retriever

@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse()

@app.get("/status")
def status():
    chunks_loaded = 0
    if os.path.exists(settings.CHUNKS_FILE):
        with open(settings.CHUNKS_FILE, "r", encoding="utf-8") as f:
            chunks_loaded = len(json.load(f))
            
    return {
        "chunks_loaded": chunks_loaded,
        "llm_provider": settings.LLM_PROVIDER
    }

@app.post("/ingest", response_model=IngestResponse)
def ingest_documents():
    # We call the ingest script's main function to handle full pipeline
    import ingest
    try:
        ingest.main()
        
        # Reinitialize retriever to pick up new BM25 chunks
        global retriever
        retriever = None  # Force re-initialization on next use
        
        return IngestResponse(
            message="Ingestion completed successfully.",
            chunks_created=1 # We just return 1 as a stub since ingest script handles logs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    top_chunks = get_retriever().retrieve(request.question, top_k=settings.TOP_K)
    
    # Load all chunks for full skill analysis (if needed)
    resume_text = ""
    job_text = ""
    if os.path.exists(settings.CHUNKS_FILE):
        with open(settings.CHUNKS_FILE, "r", encoding="utf-8") as f:
            all_chunks = json.load(f)
            for chunk in all_chunks:
                filename = chunk.get("filename", "").lower()
                if "job" in filename or "description" in filename:
                    job_text += chunk.get("text", "") + "\n"
                elif "resume" in filename or filename.endswith(".pdf"):
                    resume_text += chunk.get("text", "") + "\n"
                    
    # Retrieve Chat History
    chat_history_db = get_chat_history(request.session_id)
    chat_history = chat_history_db.messages
            
    answer, sources = generator.generate(
        question=request.question, 
        top_chunks=top_chunks, 
        chat_history=chat_history,
        resume_text=resume_text, 
        job_text=job_text
    )
    
    # Save the interaction to chat history
    chat_history_db.add_user_message(request.question)
    chat_history_db.add_ai_message(answer)
    
    # Custom cleaning logic from original
    question_lower = request.question.lower()
    if "missing" in question_lower or "lack" in question_lower or "improve" in question_lower:
        if resume_text and job_text:
            analysis = analyze_skills(resume_text, job_text)
            if len(analysis["missing_skills"]) == 0:
                answer = f"No major missing skills found.\nThe resume already matches the required skills.\nSource files used: {', '.join(set([s['filename'] for s in sources]))}."

    return QueryResponse(answer=answer, sources=sources)
