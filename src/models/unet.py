import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

class DoubleConv(nn.Module):
    """(Konvolusi 3x3 => BatchNorm => ReLU) * 2"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    Arsitektur U-Net (Ronneberger et al.) untuk segmentasi semantik
    jaringan konjungtiva palpebra mata secara piksel-demi-piksel.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1, features: list = [32, 64, 128, 256]):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder (Downsampling)
        curr_in = in_channels
        for feat in features:
            self.downs.append(DoubleConv(curr_in, feat))
            curr_in = feat

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder (Upsampling)
        for feat in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2)
            )
            self.ups.append(DoubleConv(feat * 2, feat))

        # Final Conv 1x1 untuk menghasilkan peta probabilitas segmentasi biner
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []

        # Jalur Downsampling
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Jalur Upsampling dengan Skip Connections
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]

            # Penyesuaian ukuran tensor jika terjadi selisih dimensi ganjil
            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:], mode="bilinear", align_corners=True)

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        logits = self.final_conv(x)
        return torch.sigmoid(logits)


class DiceBCELoss(nn.Module):
    """
    Kombinasi Dice Loss & Binary Cross Entropy untuk segmentasi medis
    yang tangguh terhadap ketidakseimbangan kelas (class imbalance).
    """
    def __init__(self, weight_bce: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.weight_bce = weight_bce
        self.smooth = smooth

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # BCE Loss
        bce = F.binary_cross_entropy(preds, targets, reduction='mean')
        
        # Dice Loss
        preds_flat = preds.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)
        intersection = (preds_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (preds_flat.sum() + targets_flat.sum() + self.smooth)
        dice_loss = 1.0 - dice
        
        return self.weight_bce * bce + (1.0 - self.weight_bce) * dice_loss


def calculate_dice_score(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    """Menghitung metrik Dice Similarity Coefficient (DSC)"""
    preds_binary = (preds > threshold).float()
    intersection = (preds_binary * targets).sum().item()
    union = preds_binary.sum().item() + targets.sum().item()
    if union == 0:
        return 1.0
    return (2.0 * intersection) / union

