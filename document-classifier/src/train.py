# Author: Anushree R
# Email:  anushreerpoojary2611@gmail.com
# GitHub: github.com/AnushreeRPoojary

import os
import json
from pathlib import Path
from datasets import load_dataset
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    TrainingArguments,
    Trainer,
)
import torch
import numpy as np
from torchvision import transforms
import evaluate

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models" / "vit-doc-classifier"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CKPT = "google/vit-base-patch16-224-in21k"

# ── Load processor ─────────────────────────────────────────────────────────────
processor = ViTImageProcessor.from_pretrained(MODEL_CKPT)

# ── Augmentation pipeline (train only) ─────────────────────────────────────────
augment = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
])

# ── Dataset ────────────────────────────────────────────────────────────────────
def load_data():
    dataset  = load_dataset("imagefolder", data_dir=str(DATA_DIR))
    labels   = dataset["train"].features["label"].names
    id2label = {i: l for i, l in enumerate(labels)}
    label2id = {l: i for i, l in enumerate(labels)}
    print(f"✅ Labels found: {labels}")
    print(f"✅ Train size  : {len(dataset['train'])} images")
    print(f"✅ Val size    : {len(dataset['validation'])} images")
    return dataset, id2label, label2id

# ── Transform with augmentation (for training) ─────────────────────────────────
def train_transform(batch):
    images = []
    for img in batch["image"]:
        img = img.convert("RGB")
        img = augment(img)        # ← augmentation happens here!
        images.append(img)
    inputs = processor(images, return_tensors="pt")
    inputs["labels"] = batch["label"]
    return inputs

# ── Transform without augmentation (for validation) ────────────────────────────
def val_transform(batch):
    inputs = processor(
        [img.convert("RGB") for img in batch["image"]],
        return_tensors="pt"
    )
    inputs["labels"] = batch["label"]
    return inputs

# ── Metrics ────────────────────────────────────────────────────────────────────
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy_metric.compute(predictions=preds, references=labels)

# ── Train ──────────────────────────────────────────────────────────────────────
def train():
    dataset, id2label, label2id = load_data()

    # Apply different transforms to train vs validation
    train_ds = dataset["train"].map(train_transform, batched=True, remove_columns=["image"])
    val_ds   = dataset["validation"].map(val_transform, batched=True, remove_columns=["image"])

    train_ds.set_format("torch")
    val_ds.set_format("torch")

    model = ViTForImageClassification.from_pretrained(
        MODEL_CKPT,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        num_train_epochs=10,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print("🚀 Starting training with augmentation...")
    trainer.train()

    # Save model + processor
    model.save_pretrained(str(MODEL_DIR))
    processor.save_pretrained(str(MODEL_DIR))

    # Save label map
    label_map = {"id2label": id2label, "label2id": label2id}
    with open(MODEL_DIR / "label_map.json", "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"✅ Model saved to {MODEL_DIR}")
    print(f"✅ Labels: {id2label}")

if __name__ == "__main__":
    train()