from typing import Tuple, List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from core.config import settings
from utils.skills import skills_to_text, analyze_skills
from langchain_core.language_models.chat_models import BaseChatModel
from core.logger import get_logger

logger = get_logger(__name__)

class AnswerGenerator:
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a Smart Recruitment RAG Assistant.
Use the retrieved document context below and chat history to answer the user's question.

{analysis_text}

Retrieved Document Context:
{context}

Rules:
1. Answer strictly based on the retrieved document context and chat history.
2. If the context does not contain the answer, you must respond exactly with: "I could not find sufficient information in the indexed documents." Do not try to guess or hallucinate.
3. Keep the answer short and professional.
4. Mention source file names when providing evidence.
"""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}")
        ])
        
        self.chain = (
            RunnablePassthrough.assign(
                context=lambda x: x["context"],
                analysis_text=lambda x: x["analysis_text"]
            )
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def generate(self, question: str, top_chunks: List[Dict], chat_history: List[Any], resume_text: str = "", job_text: str = "") -> Tuple[str, List[Dict]]:
        if not top_chunks:
            return "I could not find sufficient information in the indexed documents.", []

        # Format context
        context_parts = []
        for chunk in top_chunks:
            filename = chunk.get("filename", "Unknown File")
            text = chunk.get("text", "")[:settings.MAX_CHARS_PER_CHUNK]
            context_parts.append(f"File: {filename}\nContent:\n{text}")
        retrieved_context = "\n\n".join(context_parts)

        # Format analysis
        analysis_text = ""
        if resume_text or job_text:
            analysis = analyze_skills(resume_text, job_text)
            if analysis:
                analysis_text = f"""
Verified Skill Analysis:
Job Required Skills: {skills_to_text(analysis["job_skills"], "No job skills found.")}
Resume Skills Found: {skills_to_text(analysis["resume_skills"], "No resume skills found.")}
Matched Skills: {skills_to_text(analysis["matched_skills"], "No matched skills found.")}
Missing Skills: {skills_to_text(analysis["missing_skills"], "No major missing skills found.")}
Additional Resume Skills: {skills_to_text(analysis["additional_skills"], "No additional skills found.")}
Match Score: {analysis["match_score"]}%
Decision: {analysis["decision"]}
"""

        # Execute LCEL chain
        answer = self.chain.invoke({
            "context": retrieved_context,
            "analysis_text": analysis_text,
            "question": question,
            "chat_history": chat_history
        })
        
        # Format sources
        sources = []
        for chunk in top_chunks:
            sources.append({
                "filename": chunk.get("filename", "Unknown File"),
                "chunk_id": chunk.get("chunk_id", "N/A"),
                "score": round(chunk.get("score", 0), 3),
                "preview": chunk.get("text", "")[:180].replace("\n", " ")
            })

        return answer, sources
