"""
Build train/val splits from downloaded dataset.

If the HuggingFace download already produced train/val splits in data/raw/,
this copies them into data/processed/. Otherwise splits from a flat directory.

Produces:
  data/processed/
    train/{alert, drowsy}/
    val/{alert, drowsy}/
"""
import shutil
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, PROCESSED_DIR, VAL_SPLIT, SEED

random.seed(SEED)

_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def preprocess():
    train_src = DATA_DIR / "train"
    # HuggingFace may name the val split "validation" or "val"
    val_src = DATA_DIR / "validation" if (DATA_DIR / "validation").exists() else DATA_DIR / "val"

    if train_src.exists() and val_src.exists():
        print("Pre-split dataset detected — copying splits...")
        _copy_split(train_src, PROCESSED_DIR / "train")
        _copy_split(val_src, PROCESSED_DIR / "val")
    elif train_src.exists():
        print("Train split only — splitting into train/val...")
        _split_from_flat(train_src, PROCESSED_DIR / "train", PROCESSED_DIR / "val")
    else:
        print("No splits found — splitting raw data...")
        _split_from_flat(DATA_DIR, PROCESSED_DIR / "train", PROCESSED_DIR / "val")

    print(f"Done. Processed data at: {PROCESSED_DIR}")


def _copy_split(src: Path, dest: Path):
    for class_dir in sorted(src.iterdir()):
        if not class_dir.is_dir():
            continue
        images = [f for f in class_dir.glob("*.*") if f.suffix.lower() in _IMG_EXT]
        out = dest / class_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for img in images:
            shutil.copy2(img, out / img.name)
        print(f"  {dest.name}/{class_dir.name}: {len(images)} images")


def _split_from_flat(src: Path, train_dest: Path, val_dest: Path):
    for class_dir in sorted(src.iterdir()):
        if not class_dir.is_dir():
            continue
        images = [f for f in class_dir.glob("*.*") if f.suffix.lower() in _IMG_EXT]
        random.shuffle(images)
        n_val = max(1, int(len(images) * VAL_SPLIT))
        val_imgs, train_imgs = images[:n_val], images[n_val:]

        for split_imgs, dest in [(train_imgs, train_dest), (val_imgs, val_dest)]:
            out = dest / class_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for img in split_imgs:
                shutil.copy2(img, out / img.name)

        print(f"  {class_dir.name}: {len(train_imgs)} train / {len(val_imgs)} val")


if __name__ == "__main__":
    preprocess()
