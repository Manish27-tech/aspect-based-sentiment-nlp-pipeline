"""FastAPI service and static browser UI for the ABSA pipeline."""
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .aspects import ASPECT_KEYWORDS
from .config import WEB_DIR
from .pipeline import analyze_batch, analyze_review, model_info

app = FastAPI(
    title="Aspect-Based Sentiment NLP Pipeline",
    description="Splits product reviews into clauses, finds aspects and predicts sentiment per aspect.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=4000)
    explain: bool = False


class BatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=50)
    explain: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/aspects")
def aspects() -> dict:
    return {"aspects": sorted(ASPECT_KEYWORDS.keys()), "keywords": ASPECT_KEYWORDS}


@app.get("/model-info")
def info() -> dict:
    return model_info()


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be blank")
    return analyze_review(text, explain=req.explain)


@app.post("/predict/batch")
def predict_batch(req: BatchRequest) -> dict:
    texts = [t.strip() for t in req.texts if t and t.strip()]
    if not texts:
        raise HTTPException(status_code=422, detail="texts must contain non-blank items")
    results = analyze_batch(texts)
    if req.explain:
        results = [analyze_review(t, explain=True) for t in texts]
    return {"count": len(results), "results": results}


@app.get("/")
def index():
    path = Path(WEB_DIR) / "index.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="web UI not found")
    return FileResponse(path)


if Path(WEB_DIR).exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
