# Author: Anushree R
# Email:  anushreerpoojary2611@gmail.com
# GitHub: github.com/AnushreeRPoojary

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
import numpy as np
import json
import io
import time

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DocVerify AI",
    description="Indian Identity Document Classifier powered by Vision Transformer (ViT)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model loading ──────────────────────────────────────────────────────────────
MODEL = None
PROCESSOR = None
ID2LABEL = None

def load_model():
    global MODEL, PROCESSOR, ID2LABEL

    BASE_DIR = Path(__file__).resolve().parent
    model_dir = BASE_DIR / "models" / "vit-doc-classifier"

    if not model_dir.exists():
        raise RuntimeError(f"Model not found at {model_dir}. Run: python src/train.py")

    from transformers import ViTForImageClassification, ViTImageProcessor

    PROCESSOR = ViTImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    MODEL = ViTForImageClassification.from_pretrained(
        str(model_dir),
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    MODEL.eval()

    label_map_path = model_dir / "label_map.json"
    if label_map_path.exists():
        with open(label_map_path) as f:
            maps = json.load(f)
        ID2LABEL = {int(k): v for k, v in maps["id2label"].items()}
    else:
        ID2LABEL = MODEL.config.id2label

    print(f"✅ Model loaded — labels: {ID2LABEL}")


@app.on_event("startup")
def startup_event():
    load_model()


# ── Schemas ────────────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    label: str
    confidence: float
    all_scores: dict
    inference_time_ms: float
    status: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    labels: list


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/", tags=["General"])
def root():
    return {
        "app": "DocVerify AI",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "labels": list(ID2LABEL.values()) if ID2LABEL else [],
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(
    file: UploadFile = File(..., description="JPG/PNG image of an Indian ID document"),
    threshold: float = 0.6,
):
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only JPG/PNG images are supported.")

    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Try again shortly.")

    # Read image
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image. Please upload a valid JPG/PNG.")

    # Inference
    start = time.time()
    inputs = PROCESSOR(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = MODEL(**inputs)
    probs = F.softmax(outputs.logits, dim=-1).squeeze().numpy()
    elapsed_ms = (time.time() - start) * 1000

    idx = int(np.argmax(probs))
    conf = float(probs[idx])

    return PredictionResponse(
        label=ID2LABEL[idx] if conf >= threshold else "uncertain",
        confidence=round(conf, 4),
        all_scores={ID2LABEL[i]: round(float(p), 4) for i, p in enumerate(probs)},
        inference_time_ms=round(elapsed_ms, 2),
        status="success",
    )
