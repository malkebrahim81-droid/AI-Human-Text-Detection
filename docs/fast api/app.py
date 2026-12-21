"""
FastAPI backend for AI-Generated vs Human Text Detection (DistilBERT).

Run:
    pip install -r requirements_api.txt
    uvicorn app:app --reload

Then open http://127.0.0.1:8000/docs to try it.
The fine-tuned model must be in the folder `models/distilbert`
(or set the MODEL_DIR environment variable).
"""
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.getenv("MODEL_DIR", "models/distilbert")
MAX_LEN = 256
LABELS = {0: "Human", 1: "AI"}

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the model once when the server starts
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    state["model"] = model
    state["device"] = device
    yield
    state.clear()


app = FastAPI(title="AI vs Human Text Detector", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    label: str
    label_id: int
    confidence: float
    probabilities: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "model_dir": MODEL_DIR, "device": state.get("device")}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty.")

    inputs = state["tokenizer"](
        text, truncation=True, max_length=MAX_LEN, return_tensors="pt"
    ).to(state["device"])

    with torch.no_grad():
        logits = state["model"](**inputs).logits

    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    label_id = probs.index(max(probs))

    return PredictResponse(
        label=LABELS[label_id],
        label_id=label_id,
        confidence=round(probs[label_id], 4),
        probabilities={LABELS[i]: round(p, 4) for i, p in enumerate(probs)},
    )
