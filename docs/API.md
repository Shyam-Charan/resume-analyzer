# Resume Intelligence API

The API exposes the repository's existing matching logic through a simple upload workflow.
It does not replace the underlying algorithms: it calls the parser, skill analyzer,
word-count/TF-IDF matcher and optional embedding-based requirement retrieval.

## Run

```bash
python -m pip install -r requirements-api.txt
uvicorn api.main:app --reload
```

OpenAPI UI: `http://127.0.0.1:8000/docs`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/analyze` | Upload one job description and multiple resumes |

The `/analyze` endpoint accepts multipart form data:
- `job_description`: one PDF, TXT or MD file.
- `resumes`: one or more PDF, TXT or MD files (up to 30).
- `semantic`: optional boolean; enables the FastEmbed retrieval pipeline.
- `threshold`: optional similarity threshold in [-1, 1].

Each candidate result contains a rank, skill-match percentage, text similarity,
TF-IDF similarity, matched skills and missing skills. When semantic mode is enabled,
the response also includes requirement-level similarity and retrieved resume evidence.

## Data handling and limitations

- Each upload is limited to 5 MiB and processed in a temporary directory.
- Uploaded files are not retained by the application after the request completes.
- PDF extraction relies on selectable text; scanned PDFs require OCR, which is not
  implemented in this version.
- The skill vocabulary is explicit and finite. It can miss synonyms and skills outside
  the vocabulary.
- TF-IDF ranks candidates relative to the submitted batch; scores should not be read
  as calibrated hiring probabilities.
- Semantic thresholds are model-dependent and should be calibrated on labelled pairs.
- The application provides decision support only and must not automatically reject candidates.
