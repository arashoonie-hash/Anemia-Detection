import io
import time
import base64
import sys
from pathlib import Path

# Pastikan root workspace selalu terdaftar di sys.path agar impor aman
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session

from config import (
    DEVICE,
    IMAGE_SIZE,
    WHO_THRESHOLDS,
    SEVERITY_CUTOFFS,
    MODEL_CONFIG,
    UPLOAD_DIR,
    BASE_DIR
)
from src.preprocessing.color_extractor import (
    extract_color_features,
    normalize_color_gray_world,
    calculate_image_quality
)
from src.preprocessing.eye_segmenter import EyeConjunctivaSegmenter
from src.models.cnn_model import ConjunctivaAnemiaCNN
from src.models.unet import UNet
from src.models.gradcam import ConjunctivaGradCAM
from src.database.session import get_db, engine, Base
from src.database.models import Patient, ConjunctivaImage, ModelInferenceLog
from src.reporting.clinical_report import generate_html_clinical_report

# Inisialisasi basis data
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Anemia Eye Diagnostic AI, U-Net & Clinical Reporting System",
    description="Sistem Instrumentasi Cerdas Deteksi Anemia Berbasis Segmentasi U-Net, CNN, Fotometri & Pelaporan Medis",
    version="1.4.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

segmenter = EyeConjunctivaSegmenter()
model = None
gradcam_engine = None

img_transforms = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.on_event("startup")
def startup_event():
    global model, gradcam_engine, segmenter
    weights_path = MODEL_CONFIG["best_model_path"]
    model = ConjunctivaAnemiaCNN(color_feature_dim=6, pretrained=False)
    if weights_path.exists():
        try:
            model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
            print(f"[✓] Bobot model CNN berhasil dimuat dari: {weights_path}")
        except Exception as e:
            print(f"[!] Gagal memuat bobot tersimpan ({e}).")
    else:
        print("[!] File bobot belum ditemukan. Model berjalan dalam mode inisialisasi awal.")
        
    model.to(DEVICE)
    model.eval()

    try:
        gradcam_engine = ConjunctivaGradCAM(model)
        print("[✓] Mesin Explainable AI (Grad-CAM) berhasil diaktifkan.")
    except Exception as e:
        print(f"[!] Gagal menginisialisasi Grad-CAM: {e}")

frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

@app.get("/")
def read_root():
    index_file = BASE_DIR / "frontend" / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {
        "service": "Anemia Detection Biomedical API",
        "status": "Online",
        "unet_segmenter_active": segmenter.unet_model is not None,
        "xai_gradcam_enabled": gradcam_engine is not None,
        "device": DEVICE,
        "docs_url": "/docs"
    }

@app.get("/api/v1/who-guidelines")
def get_who_guidelines():
    return {
        "organization": "World Health Organization (WHO)",
        "unit": "g/dL",
        "cutoffs": WHO_THRESHOLDS,
        "severity_levels": {
            "normal": "Nilai Hb di atas ambang batas populasi",
            "mild": "Antara 11.0 g/dL hingga ambang batas",
            "moderate": "8.0 - 10.9 g/dL",
            "severe": "< 8.0 g/dL"
        }
    }

@app.post("/api/v1/predict-anemia")
async def predict_anemia(
    file: UploadFile = File(..., description="Foto konjungtiva mata dari kamera ponsel / webcam"),
    gender: str = Form("female", description="male atau female"),
    is_pregnant: bool = Form(False, description="Status kehamilan untuk pasien wanita"),
    patient_age: int = Form(25, description="Usia pasien dalam tahun"),
    db: Session = Depends(get_db)
):
    start_time = time.time()
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa citra.")
    
    content = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Format citra rusak.")

    save_filename = f"capture_{int(time.time()*1000)}.jpg"
    save_path = UPLOAD_DIR / save_filename
    with open(save_path, "wb") as f:
        f.write(content)

    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 1. Pengecekan Kualitas Citra
    quality = calculate_image_quality(img_bgr)
    warning_msg = []
    if not quality["is_sharp"]:
        warning_msg.append("Citra agak buram/goyang. Lensa disarankan lebih fokus.")
    if not quality["is_well_lit"]:
        warning_msg.append("Pencahayaan kurang optimal (terlalu gelap atau overexposed).")

    # 2. Segmentasi U-Net pada Konjungtiva Palpebra
    roi_bgr, binary_mask, roi_meta = segmenter.extract_conjunctiva_roi(img_bgr)
    
    mask_overlay_bgr = segmenter.create_mask_overlay(img_bgr, binary_mask)
    _, buf_mask = cv2.imencode('.jpg', mask_overlay_bgr)
    unet_mask_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf_mask).decode('utf-8')}"

    # 3. Normalisasi Warna & Fitur Fotometri
    roi_norm = normalize_color_gray_world(roi_bgr)
    color_features = extract_color_features(roi_norm)
    tensor_color = torch.tensor(color_features, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    # 4. Transformasi Tensor untuk CNN
    roi_rgb = cv2.cvtColor(roi_norm, cv2.COLOR_BGR2RGB)
    roi_pil = Image.fromarray(roi_rgb)
    tensor_img = img_transforms(roi_pil).unsqueeze(0).to(DEVICE)

    # 5. Inferensi CNN & Grad-CAM Heatmap
    gradcam_b64 = None
    try:
        if gradcam_engine is not None:
            heatmap = gradcam_engine.generate_heatmap(tensor_img, tensor_color, target_task="regression")
            _, gradcam_b64 = gradcam_engine.overlay_heatmap(roi_bgr, heatmap, alpha=0.45)
    except Exception as e:
        print(f"[!] Grad-CAM warning: {e}")

    with torch.no_grad():
        pred_hb_tensor, pred_cls_tensor = model(tensor_img, tensor_color)
        estimated_hb = float(pred_hb_tensor.item())
        anemia_prob = float(pred_cls_tensor.item())

    estimated_hb = max(5.0, min(19.0, estimated_hb))

    applicable_threshold = WHO_THRESHOLDS["female"]
    if gender.lower() == "male":
        applicable_threshold = WHO_THRESHOLDS["male"]
    elif is_pregnant:
        applicable_threshold = WHO_THRESHOLDS["pregnant_female"]
    elif patient_age < 15:
        applicable_threshold = WHO_THRESHOLDS["child"]

    is_anemic = estimated_hb < applicable_threshold

    if estimated_hb < SEVERITY_CUTOFFS["severe"]:
        severity = "Severe"
    elif SEVERITY_CUTOFFS["severe"] <= estimated_hb < SEVERITY_CUTOFFS["moderate"]:
        severity = "Moderate"
    elif SEVERITY_CUTOFFS["moderate"] <= estimated_hb < applicable_threshold:
        severity = "Mild"
    else:
        severity = "Normal"

    elapsed_ms = (time.time() - start_time) * 1000

    # 6. Database Logging
    inference_id = None
    try:
        new_patient = Patient(
            gender=gender.lower(),
            age=patient_age,
            pregnancy_status=is_pregnant
        )
        db.add(new_patient)
        db.flush()

        new_image = ConjunctivaImage(
            patient_id=new_patient.patient_id,
            raw_image_path=str(save_path),
            blur_score_laplacian=quality["blur_score"],
            erythema_index=float(color_features[5]),
            mean_lab_a=float(color_features[1])
        )
        db.add(new_image)
        db.flush()

        inference_log = ModelInferenceLog(
            image_id=new_image.image_id,
            model_version="1.4.0-unet-efficientnet-hybrid",
            predicted_hb=round(estimated_hb, 2),
            anemia_risk_level=severity,
            confidence_score=round(anemia_prob, 4),
            who_threshold_applied=applicable_threshold,
            execution_time_ms=round(elapsed_ms, 2)
        )
        db.add(inference_log)
        db.commit()
        inference_id = inference_log.inference_id
    except Exception as db_err:
        db.rollback()
        print(f"[!] Database log error: {db_err}")

    response_payload = {
        "status": "success",
        "inference_id": inference_id,
        "inference_time_ms": round(elapsed_ms, 2),
        "patient_info": {
            "gender": gender,
            "age": patient_age,
            "is_pregnant": is_pregnant
        },
        "quality_audit": quality,
        "quality_warning": warning_msg if len(warning_msg) > 0 else None,
        "segmentation": {
            "method": roi_meta.get("method", "heuristic"),
            "bbox": roi_meta.get("bbox"),
            "mask_overlay_base64": unet_mask_b64
        },
        "measurements": {
            "estimated_hb_level": round(estimated_hb, 2),
            "unit": "g/dL",
            "threshold_applied": applicable_threshold,
            "anemia_detected": is_anemic,
            "severity_classification": severity,
            "confidence_probability": round(anemia_prob, 4)
        },
        "color_diagnostics": {
            "erythema_index": round(float(color_features[5]), 4),
            "mean_cielab_a_redness": round(float(color_features[1]), 2),
            "mean_luminance_L": round(float(color_features[0]), 2)
        },
        "explainable_ai": {
            "gradcam_heatmap_available": gradcam_b64 is not None,
            "gradcam_image_base64": gradcam_b64
        },
        "clinical_disclaimer": "PERINGATAN MEDIS: Instrumen skrining awal berbantuan AI dan bukan pengganti pengujian darah lengkap (CBC) laboratorium resmi."
    }

    return response_payload

@app.post("/api/v1/generate-report")
async def generate_report_endpoint(data: dict):
    """Menghasilkan lembar laporan medis resmi siap cetak / simpan PDF."""
    html_content = generate_html_clinical_report(data)
    return HTMLResponse(content=html_content)

@app.get("/api/v1/patients/history")
def get_patient_history(limit: int = 20, db: Session = Depends(get_db)):
    logs = (
        db.query(ModelInferenceLog)
        .order_by(ModelInferenceLog.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "inference_id": log.inference_id,
            "predicted_hb": log.predicted_hb,
            "anemia_risk": log.anemia_risk_level,
            "confidence": log.confidence_score,
            "who_cutoff": log.who_threshold_applied,
            "timestamp": log.created_at.isoformat() if log.created_at else None
        }
        for log in logs
    ]

if __name__ == "__main__":
    import uvicorn
    print("\n[+] Menjalankan Anemia Eye Diagnostic Server...")
    print("[+] Buka browser di: http://localhost:8000/")
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)

