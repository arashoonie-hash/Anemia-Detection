import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from pathlib import Path

class ConjunctivaAnemiaCNN(nn.Module):
    """
    Dual-Branch Hybrid CNN:
    - Branch 1: Deep Spatial Feature Extractor (EfficientNet-B0)
    - Branch 2: Dense Multi-layer Photometric & Color-Space Feature Network
    - Dual Output:
        1. Regresi Nilai Hemoglobin kuantitatif (g/dL)
        2. Probabilitas Klasifikasi Biner Anemia (Sigmoid)
    """
    def __init__(self, color_feature_dim: int = 6, pretrained: bool = True):
        super(ConjunctivaAnemiaCNN, self).__init__()
        
        # Branch 1: CNN Backbone
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base_model = efficientnet_b0(weights=weights)
        
        # Ambil layer ekstraksi fitur konvolusional
        self.feature_extractor = base_model.features
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Proyeksi fitur konvolusi (1280 -> 128)
        self.cnn_fc = nn.Sequential(
            nn.Linear(1280, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.3)
        )
        
        # Branch 2: Color Space & Erythema Index Dense Network (6 -> 32 -> 16)
        self.color_fc = nn.Sequential(
            nn.Linear(color_feature_dim, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU()
        )
        
        # Fusion Layer: Menggabungkan 128 (CNN) + 16 (Color Stats) = 144
        self.fusion = nn.Sequential(
            nn.Linear(128 + 16, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.25)
        )
        
        # Head 1: Estimasi Kontinu Nilai Hemoglobin (g/dL)
        self.regression_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1)
        )
        
        # Head 2: Klasifikasi Biner Risiko Anemia (0: Normal, 1: Anemic)
        self.classification_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x_img: torch.Tensor, x_color: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Branch 1: Forward pass citra CNN
        feat = self.feature_extractor(x_img)
        feat = self.global_pool(feat)
        feat = torch.flatten(feat, 1)
        feat_cnn = self.cnn_fc(feat)
        
        # Branch 2: Forward pass vektor warna fotometri
        feat_color = self.color_fc(x_color)
        
        # Fusion
        fused = torch.cat((feat_cnn, feat_color), dim=1)
        latent = self.fusion(fused)
        
        # Multi-task outputs
        predicted_hb = self.regression_head(latent)
        anemia_prob = self.classification_head(latent)
        
        return predicted_hb, anemia_prob


def load_trained_model(weights_path: Path | str, device: str = "cpu") -> ConjunctivaAnemiaCNN:
    """
    Fungsi utilitas untuk memuat model dengan bobot tersimpan.
    """
    model = ConjunctivaAnemiaCNN(pretrained=False)
    weights_path = Path(weights_path)
    if weights_path.exists():
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

