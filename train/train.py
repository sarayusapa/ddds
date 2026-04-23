"""
Train ViT drowsiness classifier.

Usage:
  python train/train.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from config import (
    BATCH_SIZE, EVAL_BATCH_SIZE, EPOCHS, LR, ADAM_BETAS, ADAM_EPS,
    PROCESSED_DIR, MODEL_PATH, IMG_SIZE, MODELS_DIR, SEED,
)
from models.cnn import DrowsinessViT

torch.manual_seed(SEED)

# ViT models expect [-1, 1] normalized inputs
_MEAN = [0.5, 0.5, 0.5]
_STD = [0.5, 0.5, 0.5]

TRAIN_TF = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

VAL_TF = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


def train():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    train_ds = datasets.ImageFolder(str(PROCESSED_DIR / "train"), transform=TRAIN_TF)
    val_ds = datasets.ImageFolder(str(PROCESSED_DIR / "val"), transform=VAL_TF)

    print(f"Classes: {train_ds.classes}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = DrowsinessViT(num_classes=len(train_ds.classes), pretrained=True).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=ADAM_BETAS, eps=ADAM_EPS)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, correct, total = 0.0, 0, 0

        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [train]"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item() * imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += imgs.size(0)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(imgs)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += imgs.size(0)

        val_acc = val_correct / val_total
        print(
            f"  loss: {train_loss/total:.4f} | "
            f"train acc: {correct/total:.3f} | "
            f"val acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> Saved (val acc: {val_acc:.3f})")

    print(f"\nBest val acc: {best_val_acc:.3f} | Saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
