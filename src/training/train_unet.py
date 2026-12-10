import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

from config import WEIGHTS_DIR, DATA_DIR, DEVICE
from src.models.unet import UNet, DiceBCELoss, calculate_dice_score

class ConjunctivaSegmentationDataset(Dataset):
    """Dataset untuk pelatihan segmentasi U-Net"""
    def __init__(self, img_dir: Path, mask_dir: Path, size=(256, 256)):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.size = size
        self.images = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg"))
        
        self.img_transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.mask_dir / f"mask_{img_path.name}"
        
        pil_img = Image.open(img_path).convert("RGB")
        tensor_img = self.img_transform(pil_img)
        
        if mask_path.exists():
            pil_mask = Image.open(mask_path).convert("L")
            tensor_mask = self.mask_transform(pil_mask)
            tensor_mask = (tensor_mask > 0.5).float()
        else:
            # Fallback: Buat mask elips anatomis di kelopak bawah
            w, h = self.size
            mask_arr = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask_arr, (w // 2, int(h * 0.65)), (int(w * 0.35), int(h * 0.15)), 0, 0, 360, 255, -1)
            pil_mask = Image.fromarray(mask_arr)
            tensor_mask = self.mask_transform(pil_mask)

        return tensor_img, tensor_mask


def generate_synthetic_segmentation_data(img_dir: Path, mask_dir: Path, n_samples: int = 30):
    """Membuat sampel data citra + ground-truth mask untuk verifikasi pipeline U-Net"""
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    if len(list(img_dir.glob("*.png"))) >= n_samples:
        return

    print(f"[*] Menghasilkan {n_samples} data sintetis untuk pelatihan U-Net...")
    for i in range(n_samples):
        # Citra mata tiruan
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        img[:] = (120, 100, 110)  # Warna kulit sekitar
        
        # Sklera (putih mata)
        cv2.ellipse(img, (128, 90), (70, 35), 0, 0, 360, (230, 230, 235), -1)
        # Iris (bola mata)
        cv2.circle(img, (128, 90), 22, (40, 60, 50), -1)
        # Pupil
        cv2.circle(img, (128, 90), 10, (15, 15, 15), -1)
        
        # Konjungtiva palpebra bawah (merah vaskular di kelopak bawah)
        cv2.ellipse(img, (128, 160), (60, 20), 0, 0, 360, (80, 70, 185), -1)

        # Mask ground truth konjungtiva
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(mask, (128, 160), (60, 20), 0, 0, 360, 255, -1)

        filename = f"eye_unet_sample_{i:04d}.png"
        cv2.imwrite(str(img_dir / filename), img)
        cv2.imwrite(str(mask_dir / f"mask_{filename}"), mask)


def train_unet(epochs: int = 15, batch_size: int = 4, lr: float = 1e-3):
    unet_img_dir = DATA_DIR / "unet_dataset" / "images"
    unet_mask_dir = DATA_DIR / "unet_dataset" / "masks"
    
    generate_synthetic_segmentation_data(unet_img_dir, unet_mask_dir)
    
    dataset = ConjunctivaSegmentationDataset(unet_img_dir, unet_mask_dir)
    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    criterion = DiceBCELoss(weight_bce=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_dice = 0.0
    save_path = WEIGHTS_DIR / "conjunctiva_unet_best.pth"

    print(f"\n[+] Memulai Pelatihan Model U-Net pada Perangkat: {DEVICE.upper()}")
    print(f"[+] Total Sampel Segmentasi: {len(dataset)} (Train: {train_size}, Val: {val_size})")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for images, masks in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            preds = model(images)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        train_loss /= train_size

        # Evaluasi Dice Score
        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                preds = model(images)
                val_dice += calculate_dice_score(preds, masks) * images.size(0)

        val_dice /= val_size
        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Loss: {train_loss:.4f} | Val Dice Score: {val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), save_path)
            print(f" -> Checkpoint bobot U-Net terbaik disimpan: {save_path}")

    print(f"\n[✓] Pelatihan U-Net Selesai. Dice Similarity Coefficient Terbaik: {best_dice:.4f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pelatihan Model U-Net Segmentasi Konjungtiva")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_unet(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

