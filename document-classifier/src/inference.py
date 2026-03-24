# Author: Anushree R
# Email:  anushreerpoojary2611@gmail.com
# GitHub: github.com/AnushreeRPoojary

import torch
import torch.nn.functional as F
import numpy as np
import json
import argparse
from pathlib import Path
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor


class DocClassifier:
    def __init__(self, model_dir: str = None):
        BASE_DIR  = Path(__file__).resolve().parent.parent
        model_dir = Path(model_dir) if model_dir else BASE_DIR / "models" / "vit-doc-classifier"

        if not model_dir.exists():
            raise FileNotFoundError(f"Model not found at {model_dir}. Run: python src/train.py")

        self.processor = ViTImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model     = ViTForImageClassification.from_pretrained(
            str(model_dir), ignore_mismatched_sizes=True, local_files_only=True
        )
        self.model.eval()

        label_map_path = model_dir / "label_map.json"
        if label_map_path.exists():
            with open(label_map_path) as f:
                maps = json.load(f)
            self.id2label = {int(k): v for k, v in maps["id2label"].items()}
        else:
            self.id2label = self.model.config.id2label

        print(f"✅ Model loaded | Labels: {self.id2label}")

    def predict(self, image_path: str, threshold: float = 0.6) -> dict:
        image  = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = F.softmax(outputs.logits, dim=-1).squeeze().numpy()
        idx   = int(np.argmax(probs))
        conf  = float(probs[idx])

        return {
            "label":      self.id2label[idx] if conf >= threshold else "uncertain",
            "raw_label":  self.id2label[idx],
            "confidence": round(conf, 4),
            "all_scores": {self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DocVerify AI — Inference")
    parser.add_argument("image",     type=str,   help="Path to document image")
    parser.add_argument("--threshold", type=float, default=0.6, help="Confidence threshold (default: 0.6)")
    args = parser.parse_args()

    clf    = DocClassifier()
    result = clf.predict(args.image, args.threshold)

    print("\n── Result ──────────────────────────")
    print(f"  Label      : {result['label']}")
    print(f"  Confidence : {result['confidence']:.1%}")
    print(f"  All scores : {result['all_scores']}")
    print("────────────────────────────────────\n")
