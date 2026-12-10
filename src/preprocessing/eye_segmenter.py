import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path

from config import DEVICE, WEIGHTS_DIR
from src.models.unet import UNet

class EyeConjunctivaSegmenter:
    """
    Segmenter konjungtiva tingkat lanjut:
    1. U-Net Deep Semantic Segmentation: Menghasilkan mask biner piksel-demi-piksel
       dari jaringan konjungtiva palpebra.
    2. MediaPipe Face Mesh & Heuristik sebagai fallback untuk lokalisasi kasar.
    """
    def __init__(self, unet_weights_path: Path | str = None):
        self.device = DEVICE
        self.unet_model = None
        
        # Inisialisasi U-Net
        default_unet_weights = Path(unet_weights_path) if unet_weights_path else (WEIGHTS_DIR / "conjunctiva_unet_best.pth")
        if default_unet_weights.exists():
            try:
                self.unet_model = UNet(in_channels=3, out_channels=1).to(self.device)
                self.unet_model.load_state_dict(torch.load(default_unet_weights, map_location=self.device))
                self.unet_model.eval()
                print(f"[✓] Model U-Net Segmenter berhasil dimuat: {default_unet_weights}")
            except Exception as e:
                print(f"[!] Gagal memuat bobot U-Net ({e}), menggunakan mode deteksi fallback.")

        # Transformasi input U-Net
        self.unet_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # MediaPipe fallback
        self.use_mediapipe = False
        try:
            import mediapipe as mp
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
            self.use_mediapipe = True
        except Exception:
            pass

        self.LEFT_LOWER_EYELID_INDICES = [145, 144, 163, 153, 154, 155]

    def segment_with_unet(self, img_bgr: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Segmentasi semantik presisi menggunakan U-Net.
        Mengembalikan: (roi_isolated_bgr, mask_binary_255, metadata)
        """
        h_orig, w_orig = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        input_tensor = self.unet_transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred_mask = self.unet_model(input_tensor)
            pred_mask = pred_mask.squeeze().cpu().numpy()

        # Resize mask ke resolusi citra asli
        mask_resized = cv2.resize(pred_mask, (w_orig, h_orig))
        binary_mask = (mask_resized > threshold).astype(np.uint8) * 255

        # Cari kontur konjungtiva
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Isolasi jaringan konjungtiva murni (nol-kan latar belakang kulit/mata)
            masked_img = cv2.bitwise_and(img_bgr, img_bgr, mask=binary_mask)
            roi_cropped = masked_img[y:y+h, x:x+w]
            
            # Jika cropping valid
            if roi_cropped.size > 0 and w > 10 and h > 10:
                meta = {
                    "method": "unet_deep_segmentation",
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "mask_pixel_count": int(np.sum(binary_mask > 0)),
                    "success": True
                }
                return roi_cropped, binary_mask, meta

        # Fallback jika mask kosong
        return self._fallback_crop(img_bgr)

    def extract_conjunctiva_roi(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Pipeline utama segmentasi konjungtiva:
        Mencoba U-Net terlebih dahulu, lalu MediaPipe, lalu heuristik.
        Mengembalikan: (roi_bgr, binary_mask, metadata)
        """
        if self.unet_model is not None:
            return self.segment_with_unet(img_bgr)

        return self._fallback_crop(img_bgr)

    def _fallback_crop(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        h, w = img_bgr.shape[:2]
        meta = {"method": "heuristic", "bbox": None, "mask_pixel_count": 0, "success": False}
        mask = np.zeros((h, w), dtype=np.uint8)

        if self.use_mediapipe and self.face_mesh is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(img_rgb)
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in self.LEFT_LOWER_EYELID_INDICES]
                pts = np.array(pts)
                x_min, y_min = np.min(pts, axis=0)
                x_max, y_max = np.max(pts, axis=0)
                
                padding_x = int((x_max - x_min) * 0.25)
                y1 = max(0, y_min)
                y2 = min(h, y1 + max(int((y_max - y_min) * 1.5), 30))
                x1 = max(0, x_min - padding_x)
                x2 = min(w, x_max + padding_x)

                roi = img_bgr[y1:y2, x1:x2]
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
                meta.update({"method": "mediapipe_landmarks", "bbox": [x1, y1, x2, y2], "success": True})
                return roi, mask, meta

        # Heuristik 30-80% tengah bawah citra
        y1, y2 = int(h * 0.45), int(h * 0.85)
        x1, x2 = int(w * 0.20), int(w * 0.80)
        roi = img_bgr[y1:y2, x1:x2]
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        meta.update({"bbox": [x1, y1, x2, y2], "success": True})
        return roi, mask, meta

    def create_mask_overlay(self, original_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """Menghasilkan visualisasi kontur hijau transparan di atas gambar asli"""
        overlay = original_bgr.copy()
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
        
        # Mask tint hijau semi-transparan
        green_layer = np.zeros_like(original_bgr)
        green_layer[:, :] = (0, 255, 0)
        mask_3ch = cv2.merge([binary_mask, binary_mask, binary_mask])
        np.copyto(overlay, cv2.addWeighted(original_bgr, 0.7, green_layer, 0.3, 0), where=(mask_3ch > 0))
        
        return overlay
