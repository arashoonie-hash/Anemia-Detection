import cv2
import numpy as np

def normalize_color_gray_world(img_bgr: np.ndarray) -> np.ndarray:
    """
    Normalisasi White Balance menggunakan algoritma Gray-World Assumption.
    Menghilangkan efek bias temperatur warna dari pencahayaan ruangan.
    """
    b, g, r = cv2.split(img_bgr)
    mean_b = np.mean(b)
    mean_g = np.mean(g)
    mean_r = np.mean(r)
    
    # Rata-rata intensitas seluruh kanal warna
    mean_gray = (mean_b + mean_g + mean_r) / 3.0
    
    # Scale faktor kanal
    scale_b = mean_gray / (mean_b + 1e-6)
    scale_g = mean_gray / (mean_g + 1e-6)
    scale_r = mean_gray / (mean_r + 1e-6)
    
    b_norm = np.clip(b * scale_b, 0, 255).astype(np.uint8)
    g_norm = np.clip(g * scale_g, 0, 255).astype(np.uint8)
    r_norm = np.clip(r * scale_r, 0, 255).astype(np.uint8)
    
    return cv2.merge([b_norm, g_norm, r_norm])


def calculate_image_quality(img_bgr: np.ndarray) -> dict:
    """
    Memeriksa kualitas citra: ketajaman (Laplacian variance) & intensitas cahaya.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Variansi Laplacian untuk mendeteksi blur
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    mean_intensity = float(np.mean(gray))
    
    is_sharp = blur_score >= 80.0
    is_well_lit = (mean_intensity >= 40.0) and (mean_intensity <= 225.0)
    
    return {
        "blur_score": float(blur_score),
        "mean_intensity": mean_intensity,
        "is_sharp": is_sharp,
        "is_well_lit": is_well_lit,
        "is_usable": is_sharp and is_well_lit
    }


def extract_color_features(roi_bgr: np.ndarray) -> np.ndarray:
    """
    Mengekstrak vektor fotometri 6-dimensi dari Region of Interest (ROI) konjungtiva:
    1. mean_L: Luminansi (CIELAB)
    2. mean_a: Aksis Hijau-Merah (korelat kuat eritrosit)
    3. mean_b: Aksis Biru-Kuning (korelat bilirubin/jaundice)
    4. std_a: Variasi kemerahan vaskular
    5. std_b: Variasi warna kanal b
    6. erythema_index: Rasio logaritmik pantulan merah vs hijau
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros(6, dtype=np.float32)

    # 1. Transformasi ke CIELAB
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    
    mean_L = float(np.mean(L))
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    std_a = float(np.std(a))
    std_b = float(np.std(b))
    
    # 2. Perhitungan Erythema Index (EI)
    # EI = log10(Red) - log10(Green)
    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) + 1.0  # hindari log(0)
    R = rgb[:, :, 0]
    G = rgb[:, :, 1]
    
    ei_matrix = np.log10(R) - np.log10(G)
    erythema_index = float(np.mean(ei_matrix))
    
    features = np.array([mean_L, mean_a, mean_b, std_a, std_b, erythema_index], dtype=np.float32)
    return features

