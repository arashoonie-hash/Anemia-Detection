import os
from pathlib import Path
import torch

# Base Directories
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = BASE_DIR / "uploads"

WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Hardware Config
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

# Image Preprocessing Config
IMAGE_SIZE = (224, 224)
COLOR_FEATURE_DIM = 6  # [mean_L, mean_a, mean_b, std_a, std_b, erythema_index]

# Image Quality Check Thresholds
MIN_BLUR_LAPLACIAN_VAR = 80.0   # Gambar dengan var < 80 dianggap terlalu buram
MIN_LIGHTING_INTENSITY = 40.0   # Rata-rata intensitas piksel minimum (terlalu gelap)
MAX_LIGHTING_INTENSITY = 225.0  # Rata-rata intensitas piksel maksimum (overexposed)

# WHO Clinical Thresholds for Hemoglobin (Hb in g/dL)
WHO_THRESHOLDS = {
    "male": 13.0,
    "female": 12.0,
    "pregnant_female": 11.0,
    "child": 11.5
}

# Severity Cutoffs (g/dL)
SEVERITY_CUTOFFS = {
    "severe": 8.0,
    "moderate": 11.0
}

# Model Hyperparameters
MODEL_CONFIG = {
    "backbone": "efficientnet_b0",
    "batch_size": 16,
    "epochs": 50,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "best_model_path": WEIGHTS_DIR / "anemia_cnn_best.pth"
}

# Database Config
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/anemia_db")

