import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import roc_auc_score, confusion_matrix
import cv2

from config import MODEL_CONFIG, WEIGHTS_DIR, DATA_DIR, DEVICE
from src.models.cnn_model import ConjunctivaAnemiaCNN
from src.training.dataset_loader import ConjunctivaDataset

def generate_sample_dataset_if_empty(csv_path: Path, img_dir: Path, n_samples: int = 40):
    """
    Menghasilkan dataset dummy untuk pengujian awal pipeline jika pengguna belum mengunduh
    dataset eksternal dari Mendeley/Kaggle.
    """
    if csv_path.exists():
        return
    
    img_dir.mkdir(parents=True, exist_ok=True)
    records = []
    
    for i in range(n_samples):
        # Simulasi: Mata pucat (Hb rendah) vs Mata merah segar (Hb normal)
        is_anemic = 1 if i % 2 == 0 else 0
        hb = np.random.uniform(7.0, 11.5) if is_anemic else np.random.uniform(12.5, 16.0)
        
        # Buat citra simulasi konjungtiva berukuran 224x224
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        # Warna konjungtiva: Anemia lebih pucat (pinkish/white), Normal lebih merah
        r_val = int(np.clip(160 + (hb - 7) * 10, 150, 250))
        g_val = int(np.clip(120 - (hb - 7) * 5, 80, 140))
        b_val = int(np.clip(120 - (hb - 7) * 5, 80, 140))
        img[:] = (b_val, g_val, r_val)
        
        # Tambahkan sedikit tekstur mikrovaskular acak
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        img_name = f"sample_conjunctiva_{i:04d}.png"
        cv2.imwrite(str(img_dir / img_name), img)
        
        records.append({
            "image_path": img_name,
            "hb_level": round(float(hb), 2),
            "gender": "female" if i % 3 == 0 else "male",
            "is_anemic": is_anemic
        })
        
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"[*] Dataset pengujian berhasil dibuat: {csv_path} ({n_samples} sampel)")


def train_anemia_model(csv_path: str, img_dir: str, epochs: int = 20, batch_size: int = 8, lr: float = 1e-4):
    csv_file = Path(csv_path)
    images_folder = Path(img_dir)
    
    generate_sample_dataset_if_empty(csv_file, images_folder)
    
    full_dataset = ConjunctivaDataset(csv_file=csv_file, img_dir=images_folder, is_train=True)
    val_size = max(1, int(0.2 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = ConjunctivaAnemiaCNN(color_feature_dim=6, pretrained=True).to(DEVICE)
    
    # Loss functions: Smooth L1 untuk regresi Hb, BCE untuk klasifikasi anemia
    reg_criterion = nn.SmoothL1Loss()
    cls_criterion = nn.BCELoss()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_mae = float("inf")
    save_path = MODEL_CONFIG["best_model_path"]
    
    print(f"\n[+] Memulai Pelatihan Model CNN di Perangkat: {DEVICE.upper()}")
    print(f"[+] Total Sampel: {len(full_dataset)} (Train: {train_size}, Val: {val_size})")
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for batch in train_loader:
            images = batch["image"].to(DEVICE)
            color_feats = batch["color_features"].to(DEVICE)
            true_hb = batch["hb_level"].to(DEVICE)
            true_cls = batch["is_anemic"].to(DEVICE)
            
            optimizer.zero_grad()
            pred_hb, pred_cls = model(images, color_feats)
            
            loss_reg = reg_criterion(pred_hb, true_hb)
            loss_cls = cls_criterion(pred_cls, true_cls)
            
            # Multi-Task Loss gabungan
            total_loss = loss_reg + 0.5 * loss_cls
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item() * images.size(0)
            
        scheduler.step()
        epoch_train_loss = running_loss / train_size
        
        # Validasi
        model.eval()
        val_mae = 0.0
        y_true_cls, y_pred_cls = [], []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(DEVICE)
                color_feats = batch["color_features"].to(DEVICE)
                true_hb = batch["hb_level"].to(DEVICE)
                true_cls = batch["is_anemic"].to(DEVICE)
                
                pred_hb, pred_cls = model(images, color_feats)
                
                val_mae += torch.sum(torch.abs(pred_hb - true_hb)).item()
                y_true_cls.extend(true_cls.cpu().numpy().flatten())
                y_pred_cls.extend(pred_cls.cpu().numpy().flatten())
                
        epoch_val_mae = val_mae / val_size
        
        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {epoch_train_loss:.4f} | Val MAE (Hb): {epoch_val_mae:.2f} g/dL")
        
        if epoch_val_mae < best_val_mae:
            best_val_mae = epoch_val_mae
            torch.save(model.state_dict(), save_path)
            print(f" -> Checkpoint bobot terbaik disimpan: {save_path}")

    print(f"\n[✓] Pelatihan Selesai. MAE Validasi Terbaik: {best_val_mae:.2f} g/dL\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pelatihan Model CNN Deteksi Anemia")
    parser.add_argument("--csv", type=str, default=str(DATA_DIR / "dataset_metadata.csv"), help="Path file CSV dataset")
    parser.add_argument("--img_dir", type=str, default=str(DATA_DIR / "images"), help="Folder citra")
    parser.add_argument("--epochs", type=int, default=15, help="Jumlah epoch")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()

    train_anemia_model(
        csv_path=args.csv,
        img_dir=args.img_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

