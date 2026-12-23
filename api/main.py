"""Upload-based API for explainable resume/JD matching.

This is a thin application layer over the repository's existing parser, skill analyzer,
TF-IDF matcher and optional semantic retrieval pipeline. Uploaded files are processed in
temporary storage and are not retained.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from src.analyzer import analyze
from src.embeddings import get_embedder
from src.matcher import match, rank_resumes
from src.parser import extract_text
from src.rag_matcher import DEFAULT_THRESHOLD, semantic_match

logger = logging.getLogger(__name__)
app = FastAPI(
    title="Resume Intelligence API",
    description="Compare multiple resumes against a job description with explainable evidence.",
    version="2.0.0",
)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_RESUMES = 30


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class CandidateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rank: int
    filename: str
    skill_match_percent: float
    text_similarity_percent: float
    tfidf_similarity_percent: float
    matched_skills: list[str]
    missing_skills: list[str]
    semantic: dict | None = None


class AnalysisResponse(BaseModel):
    candidates: list[CandidateResult]
    resume_count: int
    semantic_enabled: bool
    notes: list[str] = Field(default_factory=list)


async def _read_upload(upload: UploadFile) -> bytes:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(422, f"Unsupported file type for {upload.filename!r}. Use PDF, TXT or MD.")
    content = await upload.read(MAX_FILE_BYTES + 1)
    if not content:
        raise HTTPException(422, f"{upload.filename!r} is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(413, f"{upload.filename!r} exceeds the 5 MiB limit.")
    return content


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    return HealthResponse(status="ok", service="resume-intelligence-api", version=app.version)


@app.post("/analyze", response_model=AnalysisResponse, tags=["matching"])
async def analyze_resumes(
    job_description: Annotated[UploadFile, File(description="One PDF, TXT or MD job description")],
    resumes: Annotated[list[UploadFile], File(description="One or more candidate resumes")],
    semantic: Annotated[bool, Form()] = False,
    threshold: Annotated[float, Form(ge=-1.0, le=1.0)] = DEFAULT_THRESHOLD,
):
    """Rank resumes against one JD and return skill gaps plus similarity evidence."""
    if not resumes:
        raise HTTPException(422, "Upload at least one resume.")
    if len(resumes) > MAX_RESUMES:
        raise HTTPException(422, f"Upload no more than {MAX_RESUMES} resumes.")

    jd_bytes = await _read_upload(job_description)
    resume_payloads = [(Path(f.filename or "resume").name, await _read_upload(f)) for f in resumes]

    with tempfile.TemporaryDirectory(prefix="resume-intelligence-") as tmp:
        root = Path(tmp)
        jd_path = root / ("job_description" + Path(job_description.filename or ".txt").suffix.lower())
        jd_path.write_bytes(jd_bytes)
        jd_text = extract_text(str(jd_path))
        if not jd_text.strip():
            raise HTTPException(422, "The job description contains no extractable text.")

        resume_texts: dict[str, str] = {}
        for index, (filename, payload) in enumerate(resume_payloads):
            suffix = Path(filename).suffix.lower()
            candidate_path = root / f"candidate_{index}{suffix}"
            candidate_path.write_bytes(payload)
            text = extract_text(str(candidate_path))
            if not text.strip():
                raise HTTPException(422, f"{filename!r} contains no extractable text.")
            # Prefix duplicate names with an index to preserve distinct candidates.
            label = filename if filename not in resume_texts else f"{index + 1}_{filename}"
            resume_texts[label] = text

        ranking = rank_resumes(resume_texts, jd_text)
        rank_by_name = {name: position for position, (name, _) in enumerate(ranking, start=1)}
        tfidf_by_name = dict(ranking)
        embedder = get_embedder("fastembed") if semantic else None
        candidates = []

        for name, resume_text in resume_texts.items():
            skills = analyze(resume_text, jd_text)
            similarities = match(resume_text, jd_text)
            semantic_result = (
                semantic_match(resume_text, jd_text, embedder=embedder, threshold=threshold)
                if semantic else None
            )
            candidates.append(CandidateResult(
                rank=rank_by_name[name],
                filename=name,
                skill_match_percent=skills["score"],
                text_similarity_percent=similarities["similarity"],
                tfidf_similarity_percent=tfidf_by_name[name],
                matched_skills=skills["matched_skills"],
                missing_skills=skills["missing_skills"],
                semantic=semantic_result,
            ))

        candidates.sort(key=lambda candidate: candidate.rank)
        notes = [
            "Skill matching uses the repository's explicit skill vocabulary; it is not a hiring decision.",
            "TF-IDF scores are relative to the uploaded candidate set and this job description.",
            "Uploaded files are processed in temporary storage and discarded after the request.",
        ]
        if semantic:
            notes.append("Semantic coverage depends on the selected embedding model and threshold; calibrate on labelled examples.")
        return AnalysisResponse(
            candidates=candidates,
            resume_count=len(candidates),
            semantic_enabled=semantic,
            notes=notes,
        )
