from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models" / "weights"
ASSETS_DIR = ROOT / "assets"

# HuggingFace
VIT_MODEL_NAME = "google/vit-base-patch16-224-in21k"
HF_DATASET_NAME = "chbh7051/driver-drowsiness-detection"

# Dataset classes (alphabetical → ImageFolder index order)
CLASSES = ["alert", "drowsy"]
NUM_CLASSES = len(CLASSES)

# Single model weight
MODEL_PATH = MODELS_DIR / "drowsiness_vit.pth"

# Image size for ViT-base-patch16-224
IMG_SIZE = (224, 224)

# Training hyperparameters (matching target model card)
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 8
EPOCHS = 6
LR = 2e-4
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
VAL_SPLIT = 0.2
SEED = 42

# Inference
DROWSY_CONF = 0.5       # softmax confidence to call drowsy
CONSEC_FRAMES = 20      # consecutive drowsy frames before alert

# Alert
ALERT_SOUND = ASSETS_DIR / "alert.wav"
