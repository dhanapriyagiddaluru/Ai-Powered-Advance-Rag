import pytest
from utils.skills import extract_skills, analyze_skills

def test_extract_skills():
    text = "I have experience with Core Java, Spring Boot, and Python."
    skills = extract_skills(text)
    assert "Core Java" in skills
    assert "Spring Boot" in skills
    assert "Python" in skills
    assert "MySQL" not in skills

def test_analyze_skills():
    job_text = "Looking for a Python and Machine Learning expert."
    resume_text = "I know Python, Pandas, and Machine Learning."
    
    result = analyze_skills(resume_text, job_text)
    
    assert "Python" in result["matched_skills"]
    assert "Machine Learning" in result["matched_skills"]
    assert result["match_score"] == 100
    assert result["decision"] == "Strong Match"
