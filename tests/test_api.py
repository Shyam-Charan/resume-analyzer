"""API tests for Resume Intelligence Platform."""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "resume-intelligence-api"


def test_analyze_ranks_uploaded_text_resumes():
    jd = b"Required skills: Python, SQL, machine learning, Docker."
    resume_a = b"Skills\nPython SQL machine learning Docker\nProjects\nBuilt an ML pipeline."
    resume_b = b"Skills\nHTML CSS JavaScript\nProjects\nBuilt a static website."
    response = client.post(
        "/analyze",
        files=[
            ("job_description", ("role.txt", jd, "text/plain")),
            ("resumes", ("candidate_a.txt", resume_a, "text/plain")),
            ("resumes", ("candidate_b.txt", resume_b, "text/plain")),
        ],
        data={"semantic": "false"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["resume_count"] == 2
    assert payload["candidates"][0]["rank"] == 1
    assert "Python" in payload["candidates"][0]["matched_skills"]
    assert payload["semantic_enabled"] is False


def test_analyze_rejects_unsupported_file_type():
    response = client.post(
        "/analyze",
        files=[
            ("job_description", ("role.exe", b"not a JD", "application/octet-stream")),
            ("resumes", ("candidate.txt", b"Python", "text/plain")),
        ],
    )
    assert response.status_code == 422
