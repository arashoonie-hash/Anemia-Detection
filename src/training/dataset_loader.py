import os
from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from src.preprocessing.color_extractor import extract_color_features, normalize_color_gray_world

class ConjunctivaDataset(Dataset):
    """
    Dataset PyTorch untuk Citra Konjungtiva Palpebra.
    Format CSV yang diharapkan memiliki kolom:
    [image_path, hb_level, gender, is_anemic]
    """
    def __init__(self, csv_file: str | Path, img_dir: str | Path = None, transform=None, is_train: bool = True):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir) if img_dir else Path("")
        self.is_train = is_train

        # Default transforms jika tidak disediakan
        if transform is not None:
            self.transform = transform
        else:
            if self.is_train:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.data_frame.iloc[idx]
        img_name = row["image_path"]
        img_path = self.img_dir / img_name if self.img_dir else Path(img_name)

        # 1. Baca citra menggunakan OpenCV
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            # Buat citra fallback jika path gambar rusak
            bgr = np.zeros((224, 224, 3), dtype=np.uint8)

        # 2. Normalisasi pencahayaan Gray-World
        bgr_norm = normalize_color_gray_world(bgr)

        # 3. Ekstraksi vektor warna fotometri (Branch 2)
        color_features = extract_color_features(bgr_norm)
        tensor_color = torch.tensor(color_features, dtype=torch.float32)

        # 4. Transformasi citra untuk CNN (Branch 1)
        rgb_norm = cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_norm)
        tensor_img = self.transform(pil_img)

        # Target label
        hb_level = float(row.get("hb_level", 12.0))
        # Label biner: 1 (Anemic) atau 0 (Normal)
        is_anemic = float(row.get("is_anemic", 1.0 if hb_level < 12.0 else 0.0))

        return {
            "image": tensor_img,
            "color_features": tensor_color,
            "hb_level": torch.tensor([hb_level], dtype=torch.float32),
            "is_anemic": torch.tensor([is_anemic], dtype=torch.float32)
        }

