"""Download driver drowsiness dataset from HuggingFace Hub."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, HF_DATASET_NAME


def download():
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    print(f"Downloading {HF_DATASET_NAME}...")
    ds = load_dataset(HF_DATASET_NAME)
    print(f"Splits available: {list(ds.keys())}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    first_split = ds[list(ds.keys())[0]]
    label_feature = first_split.features.get("label")
    label_names = label_feature.names if label_feature is not None and hasattr(label_feature, "names") else None

    for split_name, split_data in ds.items():
        print(f"Exporting '{split_name}' ({len(split_data)} samples)...")
        for i, sample in enumerate(split_data):
            img = sample["image"]
            raw_label = sample["label"]
            class_name = label_names[raw_label] if label_names else str(raw_label)

            out_dir = DATA_DIR / split_name / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            img.save(out_dir / f"{i:06d}.jpg")

    print(f"Dataset ready at: {DATA_DIR}")
    _print_structure(DATA_DIR)


def _print_structure(root: Path, indent: int = 0):
    for p in sorted(root.iterdir()):
        print("  " * indent + p.name + ("/" if p.is_dir() else ""))
        if p.is_dir() and indent < 2:
            _print_structure(p, indent + 1)


if __name__ == "__main__":
    download()
