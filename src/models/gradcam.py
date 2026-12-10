import torch
import torch.nn.functional as F
import numpy as np
import cv2
import base64
from PIL import Image
import io

class ConjunctivaGradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) untuk interpretasi
    model CNN pada citra konjungtiva palpebra.
    Menghasilkan heatmap visualisasi area vaskular yang memengaruhi prediksi model.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()
        
        # Target layer default: Layer konvolusi terakhir dari EfficientNet-B0 backbone
        if target_layer is None:
            self.target_layer = self.model.feature_extractor[-1]
        else:
            self.target_layer = target_layer

        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(self, input_tensor: torch.Tensor, color_tensor: torch.Tensor, target_task: str = "regression") -> np.ndarray:
        """
        Menghasilkan heatmap aktivasi normalisasi [0, 1].
        target_task: 'regression' (Hb value) atau 'classification' (anemia probability)
        """
        self.model.zero_grad()
        
        # Forward pass
        pred_hb, pred_cls = self.model(input_tensor, color_tensor)
        
        if target_task == "regression":
            target_scalar = pred_hb[0, 0]
        else:
            target_scalar = pred_cls[0, 0]

        # Backward pass untuk mendapatkan gradien aktivasi
        target_scalar.backward(retain_graph=True)

        # Global Average Pooling pada gradien (alpha weights)
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])

        # Bobotkan activation maps dengan gradien
        activations = self.activations[0]
        for i in range(activations.shape[0]):
            activations[i, :, :] *= pooled_gradients[i]

        # Rata-rata across channels dan aplikasikan ReLU
        heatmap = torch.mean(activations, dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)

        # Normalisasi ke [0, 1]
        max_val = np.max(heatmap)
        if max_val > 0:
            heatmap /= max_val

        return heatmap

    def overlay_heatmap(self, original_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> tuple[np.ndarray, str]:
        """
        Melapisi heatmap di atas citra konjungtiva asli dan mengembalikan citra BGR + string base64.
        """
        h, w = original_bgr.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        
        # Ubah ke colormap JET (merah = aktivasi tinggi/korelat kuat, biru = netral)
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        
        # Blending dengan gambar asli
        overlay = cv2.addWeighted(original_bgr, 1 - alpha, heatmap_colored, alpha, 0)
        
        # Konversi ke Base64 URI untuk respons web
        _, buffer = cv2.imencode('.jpg', overlay)
        b64_str = base64.b64encode(buffer).decode('utf-8')
        data_uri = f"data:image/jpeg;base64,{b64_str}"
        
        return overlay, data_uri

