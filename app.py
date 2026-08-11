import sys
from core.config import settings
from core.logger import get_logger
from vectorstore.store import NumpyVectorStore
from models.embedder import SentenceTransformerEmbedder
from models.llm import get_llm
from services.retriever import Retriever
from services.generator import AnswerGenerator
from utils.skills import analyze_skills

logger = get_logger(__name__)

def print_sources(sources):
    print("\nSources Used:")
    for source in sources:
        print(f"- {source['filename']} | Chunk {source['chunk_id']} | Score: {source['score']}")
        print(f"  Preview: {source['preview']}...")

def main():
    print("=" * 60)
    print("AI-Powered Smart Recruitment RAG System")
    print("=" * 60)
    
    try:
        vector_store = NumpyVectorStore()
        if not vector_store.chunks:
            print("Vector store is empty. Please run 'python ingest.py' first.")
            return

        embedder = SentenceTransformerEmbedder()
        llm = get_llm()
        retriever = Retriever(vector_store, embedder)
        generator = AnswerGenerator(llm)
        
        # Load full text for skill analysis (like original)
        resume_text = ""
        job_text = ""
        for chunk in vector_store.chunks:
            filename = chunk.get("filename", "").lower()
            if "job" in filename or "description" in filename:
                job_text += chunk.get("text", "") + "\n"
            elif "resume" in filename or filename.endswith(".pdf"):
                resume_text += chunk.get("text", "") + "\n"

    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        return

    print("Type 'exit' to stop.\n")

    while True:
        question = input("Ask your question: ")

        if question.lower().strip() == "exit":
            print("Thank you!")
            break

        if not question.strip():
            print("Please enter a valid question.\n")
            continue

        try:
            top_chunks = retriever.retrieve(question, top_k=settings.TOP_K)
            answer, sources = generator.generate(question, top_chunks, resume_text, job_text)
            
            # Original logic clean answer
            question_lower = question.lower()
            if "missing" in question_lower or "lack" in question_lower or "improve" in question_lower:
                analysis = analyze_skills(resume_text, job_text)
                if len(analysis["missing_skills"]) == 0:
                    answer = f"No major missing skills found.\nThe resume already matches the required Java Developer skills.\nSource files used: {', '.join(set([s['filename'] for s in sources]))}."

            print("\nAnswer:")
            print(answer)
            print_sources(sources)
            print("\n" + "-" * 60 + "\n")

        except Exception as error:
            logger.error(f"Error answering question: {error}")
            print("\nPlease check whether you already ran: python ingest.py")
            print("-" * 60 + "\n")

if __name__ == "__main__":
    main()