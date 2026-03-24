# Author: Anushree R
# Email:  anushreerpoojary2611@gmail.com
# GitHub: github.com/AnushreeRPoojary

import os
import shutil
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

def prepare(raw_dir: Path, val_split: float = 0.2, seed: int = 42):
    random.seed(seed)

    if not raw_dir.exists():
        print(f"❌ Raw directory not found: {raw_dir}")
        sys.exit(1)

    classes = [d for d in raw_dir.iterdir() if d.is_dir()]
    if not classes:
        print(f"❌ No class subfolders found in {raw_dir}")
        sys.exit(1)

    print(f"📁 Classes found: {[c.name for c in classes]}")

    for split in ["train", "validation"]:
        for cls in classes:
            (DATA_DIR / split / cls.name).mkdir(parents=True, exist_ok=True)

    for cls_dir in classes:
        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
        if not images:
            print(f"⚠️  No images found in {cls_dir}")
            continue

        random.shuffle(images)
        n_val = max(1, int(len(images) * val_split))
        val_imgs   = images[:n_val]
        train_imgs = images[n_val:]

        for img in train_imgs:
            shutil.copy(img, DATA_DIR / "train" / cls_dir.name / img.name)
        for img in val_imgs:
            shutil.copy(img, DATA_DIR / "validation" / cls_dir.name / img.name)

        print(f"✅ {cls_dir.name}: {len(train_imgs)} train | {len(val_imgs)} val")

    print(f"\n✅ Data prepared at: {DATA_DIR}")

if __name__ == "__main__":
    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE_DIR / "raw"
    prepare(raw_path)
