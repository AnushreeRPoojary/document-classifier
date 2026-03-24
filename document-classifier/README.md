# DocVerify AI 🪪
### Indian Identity Document Classifier — Powered by Vision Transformer (ViT)

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?style=flat-square)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=flat-square)

---

## Project Structure
epochs set as 10

```
doc-classifier/
├── api.py                        ← FastAPI REST backend
├
├── requirements.txt
├── .gitignore
├
│ ──   app.py                    ← Streamlit UI (calls FastAPI)
├── src/
│   ├── train.py                  ← Fine-tune ViT model
│   ├── prepare_data.py           ← Split raw images → train/val
│   └── inference.py              ← CLI inference
├── raw/                          ← Put your images here (gitignored)
│   ├── aadhaar/
│   └── pan_card/
├── data/                         ← Auto-created after prepare_data.py (gitignored)
│   ├── train/
│   └── validation/
└── models/                       ← Auto-created after train.py (gitignored)
    └── vit-doc-classifier/
```

---

## How to Run — Step by Step

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Add your images
Place 60+ images per class inside `raw/`:
```
raw/
├── aadhaar/     ← aadhaar1.jpg, aadhaar2.jpg ...
└── pan_card/    ← pan1.jpg, pan2.jpg ...
```

### Step 3 — Prepare data
```bash
python src/prepare_data.py raw/
```
This splits images into `data/train/` and `data/validation/` (80/20 split).

### Step 4 — Train the model
```bash
python src/train.py
```
Trains for 10 epochs. Saves model to `models/vit-doc-classifier/`.

### Step 5 — Run FastAPI backend (Terminal 1)
```bash
uvicorn api:app --reload --port 8000
```
API docs available at: http://localhost:8000/docs

### Step 6 — Run Streamlit frontend (Terminal 2)
```bash
streamlit run app/app.py
```
Open: http://localhost:8501

### Step 7 — Test inference from CLI
```bash
python src/inference.py path/to/image.jpg --threshold 0.6
```

---

## API Endpoints

| Method | Endpoint  | Description              |
|--------|-----------|--------------------------|
| GET    | `/`       | App info                 |
| GET    | `/health` | Health + model status    |
| POST   | `/predict`| Classify document image  |

### Example API Call
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@aadhaar.jpg" \
  -F "threshold=0.6"
```

### Response
```json
{
  "label": "aadhaar",
  "confidence": 0.9732,
  "all_scores": { "aadhaar": 0.9732, "pan_card": 0.0268 },
  "inference_time_ms": 48.3,
  "status": "success"
}
```

---

## Deploy to HuggingFace Spaces (Free)

1. Go to https://huggingface.co → New Space
2. Name: `docverify-ai` | SDK: **Docker**
3. Upload all files + `models/vit-doc-classifier/` folder
4. Your public API: `https://your-username-docverify-ai.hf.space/predict`

---

## Tech Stack

| Layer          | Tool                          |
|----------------|-------------------------------|
| Model          | ViT-Base-Patch16-224          |
| Training       | PyTorch + HuggingFace Trainer |
| REST API       | FastAPI + Uvicorn             |
| UI             | Streamlit + Plotly            |
| Containerize   | Docker                        |
| Deploy         | HuggingFace Spaces            |

---

*Built by Anushree R — AI & ML Engineer*
*B.E. Artificial Intelligence & Machine Learning, SMVITM Udupi*
