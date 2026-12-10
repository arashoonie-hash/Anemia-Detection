# Sistem Instrumentasi Deteksi Anemia Berbasis Citra Konjungtiva Mata

Aplikasi biomedis cerdas untuk deteksi non-invasif kadar hemoglobin (Hb) dan risiko anemia melalui:
1. **Segmentasi Semantik U-Net**: Mengisolasi jaringan konjungtiva palpebra mata (*palpebral conjunctiva*) secara presisi piksel-demi-piksel, membuang area non-target seperti sklera mata, pupil, dan kulit kelopak mata.
2. **Fotometri & Ruang Warna Kritis**: Ekstraksi statistik CIELAB ($a^*$ kemerahan eritrosit) dan *Erythema Index* (EI).
3. **Dual-Branch Hybrid CNN**: Prediksi regresi nilai Hb (g/dL) dan probabilitas anemia WHO.
4. **Explainable AI (Grad-CAM)**: Visualisasi peta panas atensi vaskular untuk validitas klinis.
5. **Evaluasi Klinis (Bland-Altman & ROC-AUC)**: Validasi kesepakatan (*Agreement Limits*) terhadap uji acuan laboratorium darah lengkap (CBC).
6. **Generator Lembar Laporan Medis (Printable PDF/HTML)**: Dokumentasi skrining resmi untuk rekam medis klinik/rumah sakit.
7. **Integrasi Kamera WebRTC**: Pemindaian seketika langsung dari webcam laptop atau peramban ponsel.

---

## 📑 Struktur Proyek Terpadu

```text
INSTRUMENTASI PROJEK ANEMIA/
├── config.py                      # Konfigurasi batas WHO, resolusi, threshold kualitas
├── requirements.txt               # Dependensi pustaka Python
├── Dockerfile                     # Kontainerisasi backend inferensi
├── docker-compose.yml             # Orkestrasi API + PostgreSQL
├── database/
│   └── schema.sql                 # Skema DDL PostgreSQL (Pasien, Lab CBC, Audit Log)
├── frontend/
│   └── index.html                 # UI WebRTC scanner, Masker U-Net, Grad-CAM & Cetak Laporan
├── src/
│   ├── database/
│   │   ├── session.py             # Koneksi engine SQLAlchemy (PostgreSQL + SQLite fallback)
│   │   └── models.py              # Definisi ORM tabel pasien, citra, dan log inferensi
│   ├── data/
│   │   └── prepare_dataset.py     # Standarisasi dataset klinis (Mendeley/Kaggle) & split
│   ├── models/
│   │   ├── unet.py                # Arsitektur U-Net Semantic Segmentation + DiceBCELoss
│   │   ├── cnn_model.py           # Dual-Branch Hybrid CNN (EfficientNet-B0 + Color Stats)
│   │   ├── gradcam.py             # Explainable AI (Grad-CAM) visualisasi vaskular
│   │   └── export_onnx.py         # Ekspor model ke ONNX untuk edge mobile/web runtime
│   ├── preprocessing/
│   │   ├── color_extractor.py     # CIELAB, Erythema Index (EI), Gray-World Balance
│   │   └── eye_segmenter.py       # Segmentasi U-Net + Fallback MediaPipe / Heuristik
│   ├── training/
│   │   ├── dataset_loader.py      # PyTorch Dataset loader & augmentasi
│   │   ├── train.py               # Pelatihan CNN Multi-Task Loss (Regresi + Klasifikasi)
│   │   └── train_unet.py          # Pelatihan U-Net dengan DiceBCELoss
│   ├── evaluation/
│   │   └── clinical_metrics.py    # Bland-Altman Agreement Plot & ROC-AUC Curves
│   ├── reporting/
│   │   └── clinical_report.py     # Template generator laporan skrining klinis resmi
│   └── api/
│       └── main.py                # FastAPI endpoints, Masker U-Net, Grad-CAM & Cetak PDF
├── tests/
│   └── test_pipeline.py           # Unit testing komprehensif seluruh komponen pipeline
└── README.md                      # Dokumentasi komprehensif
```

---

## 🧬 Pipeline Dua Tahap (Two-Stage Deep Learning Pipeline)

```text
Input Citra Mata (Kamera)
         │
         ▼
[ Tahap 1: Segmentasi Semantik U-Net ] ────► Menghasilkan Mask Biner Konjungtiva
         │                                   (Menghilangkan sklera, pupil, & kulit)
         ▼
[ Isolasi Jaringan Murni Konjungtiva ]
         │
         ├───► Ekstraksi Fotometri: CIELAB a*, b*, Erythema Index (EI)
         │
         ▼
[ Tahap 2: Dual-Branch Hybrid CNN ]
         │
         ├───► Branch 1: Konvolusi Spasial Mikrovaskular (EfficientNet-B0)
         └───► Branch 2: Dense Layer Statistik Warna Fotometri
         │
         ▼
[ Multi-Task Decision Heads ]
         ├───► Head 1: Estimasi Kontinu Kadar Hemoglobin (g/dL)
         ├───► Head 2: Klasifikasi Risiko Anemia Berdasarkan Kriteria WHO
         ├───► Explainability: Peta Panas Grad-CAM
         └───► Reporting: Cetak Lembar Hasil Skrining Medis (PDF)
```

---

## 🚀 Panduan Operasional

### 1. Instalasi Lingkungan
```bash
pip install -r requirements.txt
```

### 2. Jalankan Pengujian Otomatis (Unit Testing)
Menguji U-Net, CNN, Grad-CAM, Bland-Altman, dan filter fotometri:
```bash
python -m unittest tests/test_pipeline.py
```

### 3. Melatih Model U-Net Segmentasi Konjungtiva
```bash
python -m src.training.train_unet --epochs 10 --batch_size 4
```
Bobot terbaik akan tersimpan di `weights/conjunctiva_unet_best.pth`.

### 4. Melatih Model CNN Estimasi Hb
```bash
python -m src.training.train --epochs 15 --batch_size 8
```
Bobot terbaik akan tersimpan di `weights/anemia_cnn_best.pth`.

### 5. Ekspor Model ke ONNX untuk Mobile
```bash
python -m src.models.export_onnx
```

### 6. Menjalankan Server & Antarmuka Kamera Web
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Akses di peramban:
* **Aplikasi Pemindai Mata**: [http://localhost:8000/](http://localhost:8000/)
* **Dokumentasi API Swagger**: [http://localhost:8000/docs](http://localhost:8000/docs)
