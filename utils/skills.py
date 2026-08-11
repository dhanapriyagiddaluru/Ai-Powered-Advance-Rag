import re
from typing import Set, Dict, Any

SKILL_PATTERNS = {
    "Core Java": ["core java", "java"],
    "OOPs": ["oops", "oop", "object oriented", "object-oriented"],
    "Spring Boot": ["spring boot"],
    "REST API": ["rest api", "rest apis", "restful api"],
    "MySQL": ["mysql"],
    "HTML": ["html"],
    "CSS": ["css"],
    "JavaScript": ["javascript", "js"],
    "GitHub": ["github", "git"],
    "Postman": ["postman"],
    "Python": ["python"],
    "SQL": ["sql"],
    "Machine Learning": ["machine learning", "ml"],
    "NLP": ["nlp", "natural language processing"],
    "NumPy": ["numpy"],
    "Pandas": ["pandas"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "Keras": ["keras"],
    "OpenCV": ["opencv"],
    "MediaPipe": ["mediapipe"]
}

def extract_skills(text: str) -> Set[str]:
    found_skills = set()
    text_lower = text.lower()

    for skill_name, keywords in SKILL_PATTERNS.items():
        for keyword in keywords:
            pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
            if re.search(pattern, text_lower):
                found_skills.add(skill_name)
                break

    return found_skills

def analyze_skills(resume_text: str, job_text: str) -> Dict[str, Any]:
    job_skills = extract_skills(job_text)
    resume_skills = extract_skills(resume_text)

    matched_skills = sorted(job_skills.intersection(resume_skills))
    missing_skills = sorted(job_skills.difference(resume_skills))
    additional_skills = sorted(resume_skills.difference(job_skills))

    if len(job_skills) == 0:
        match_score = 0
    else:
        match_score = round((len(matched_skills) / len(job_skills)) * 100)

    if match_score >= 80:
        decision = "Strong Match"
    elif match_score >= 65:
        decision = "Suitable"
    elif match_score >= 45:
        decision = "Partially Suitable"
    else:
        decision = "Not Suitable"

    return {
        "job_skills": sorted(job_skills),
        "resume_skills": sorted(resume_skills),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "additional_skills": additional_skills,
        "match_score": match_score,
        "decision": decision
    }

def skills_to_text(items: list, empty_text: str = "No major missing skills found.") -> str:
    if len(items) == 0:
        return empty_text
    return ", ".join(items)
