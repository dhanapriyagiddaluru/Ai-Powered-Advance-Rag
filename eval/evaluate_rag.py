import os
import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from core.config import settings
from services.retriever import Retriever
from services.generator import AnswerGenerator
from models.llm import get_llm
from core.logger import get_logger

logger = get_logger(__name__)

def generate_testset():
    """Generates a mock testset for evaluation."""
    logger.info("Generating mock testset for evaluation...")
    
    # Normally this would be loaded from a human-annotated CSV/JSON
    mock_questions = [
        "Does the resume mention Java?",
        "What are the missing skills for this candidate?",
        "Is the candidate a good fit for a Python Developer role?"
    ]
    
    mock_ground_truth = [
        "Yes, the resume explicitly mentions Java.",
        "The missing skills are usually specific frameworks like Spring Boot or Hibernate if they are required by the job description but missing in the resume.",
        "Without the specific job description, it's hard to tell, but if the job requires Python and the resume has it, they could be a good fit."
    ]
    
    return mock_questions, mock_ground_truth

def evaluate_rag():
    logger.info("Starting RAG Evaluation...")
    
    questions, ground_truths = generate_testset()
    
    # Initialize pipeline
    llm = get_llm()
    retriever = Retriever()
    generator = AnswerGenerator(llm)
    
    answers = []
    contexts = []
    
    logger.info(f"Evaluating {len(questions)} questions against the RAG pipeline...")
    for q in questions:
        logger.info(f"Query: {q}")
        top_chunks = retriever.retrieve(q, top_k=settings.TOP_K)
        answer, sources = generator.generate(q, top_chunks, chat_history=[])
        
        answers.append(answer)
        contexts.append([chunk.get("text", "") for chunk in top_chunks])
    
    # Prepare Ragas dataset
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)
    
    logger.info("Running Ragas evaluation metrics...")
    
    # We use the same LLM for evaluation
    result = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=llm
    )
    
    logger.info("Evaluation Complete!")
    print("\n--- RAG Evaluation Results ---")
    print(result)

if __name__ == "__main__":
    evaluate_rag()
