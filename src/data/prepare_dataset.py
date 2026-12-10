import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import DATA_DIR
from src.preprocessing.eye_segmenter import EyeConjunctivaSegmenter
from src.preprocessing.color_extractor import calculate_image_quality

def prepare_and_clean_dataset(
    raw_images_dir: str | Path,
    raw_annotations_csv: str | Path,
    output_dir: str | Path = DATA_DIR,
    auto_crop_conjunctiva: bool = True
):
    """
    Menyiapkan, membersihkan, dan menstandarisasi dataset citra konjungtiva:
    1. Memvalidasi keberadaan berkas citra
    2. Menjalankan filter kualitas citra (blur & pencahayaan)
    3. Memotong ROI konjungtiva otomatis jika citra berupa foto wajah/mata utuh
    4. Menyusun pembagian Train / Validation / Test stratified
    """
    raw_images_path = Path(raw_images_dir)
    output_path = Path(output_dir)
    processed_img_dir = output_path / "images"
    processed_img_dir.mkdir(parents=True, exist_ok=True)

    segmenter = EyeConjunctivaSegmenter() if auto_crop_conjunctiva else None

    print(f"[*] Membaca anotasi dari: {raw_annotations_csv}")
    df_raw = pd.read_csv(raw_annotations_csv)
    
    clean_records = []
    dropped_count = 0

    print("[*] Memulai pemrosesan dan audit kualitas citra...")
    for _, row in tqdm(df_raw.iterrows(), total=len(df_raw)):
        img_name = row["image_path"]
        src_file = raw_images_path / img_name
        
        if not src_file.exists():
            dropped_count += 1
            continue

        img_bgr = cv2.imread(str(src_file))
        if img_bgr is None:
            dropped_count += 1
            continue

        # Audit kualitas citra
        quality = calculate_image_quality(img_bgr)
        # Jika gambar sangat buram (var < 30), buang dari dataset training
        if quality["blur_score"] < 30.0:
            dropped_count += 1
            continue

        # Segmentasi ROI konjungtiva jika diperlukan
        if auto_crop_conjunctiva and segmenter:
            roi_bgr, _ = segmenter.extract_conjunctiva_roi(img_bgr)
            save_img = roi_bgr if (roi_bgr is not None and roi_bgr.size > 0) else img_bgr
        else:
            save_img = img_bgr

        # Simpan citra bersih terstandarisasi
        target_filename = f"conj_{Path(img_name).stem}.png"
        target_path = processed_img_dir / target_filename
        cv2.imwrite(str(target_path), save_img)

        # Standarisasi nilai ground truth
        hb_val = float(row["hb_level"])
        gender = str(row.get("gender", "female")).lower()
        
        # Ambang batas WHO
        threshold = 13.0 if gender == "male" else 12.0
        is_anemic = 1 if hb_val < threshold else 0

        clean_records.append({
            "image_path": target_filename,
            "hb_level": hb_val,
            "gender": gender,
            "is_anemic": is_anemic,
            "blur_score": quality["blur_score"],
            "mean_intensity": quality["mean_intensity"]
        })

    df_clean = pd.DataFrame(clean_records)
    
    # Simpan dataset gabungan
    master_csv = output_path / "dataset_metadata.csv"
    df_clean.to_csv(master_csv, index=False)
    
    # Bagi menjadi Train (70%), Val (15%), Test (15%)
    train_df, temp_df = train_test_split(df_clean, test_size=0.30, random_state=42, stratify=df_clean["is_anemic"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["is_anemic"])

    train_df.to_csv(output_path / "train_split.csv", index=False)
    val_df.to_csv(output_path / "val_split.csv", index=False)
    test_df.to_csv(output_path / "test_split.csv", index=False)

    print("\n=======================================================")
    print("[✓] Preprocessing Dataset Selesai!")
    print(f"    - Total Citra Valid: {len(df_clean)}")
    print(f"    - Citra Dibuang (Rusak/Buram): {dropped_count}")
    print(f"    - Train Split: {len(train_df)} sampel")
    print(f"    - Validation Split: {len(val_df)} sampel")
    print(f"    - Test Split: {len(test_df)} sampel")
    print(f"    - Distribusi Anemia: {df_clean['is_anemic'].sum()} Anemic / {len(df_clean) - df_clean['is_anemic'].sum()} Normal")
    print(f"    - Metadata Tersimpan di: {master_csv}")
    print("=======================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pembersihan & Standardisasi Dataset Konjungtiva Anemia")
    parser.add_argument("--raw_dir", type=str, required=True, help="Folder berisi file gambar mentah")
    parser.add_argument("--raw_csv", type=str, required=True, help="File CSV mentah [image_path, hb_level, gender]")
    parser.add_argument("--output_dir", type=str, default=str(DATA_DIR), help="Folder output")
    args = parser.parse_args()

    prepare_and_clean_dataset(
        raw_images_dir=args.raw_dir,
        raw_annotations_csv=args.raw_csv,
        output_dir=args.output_dir
    )

