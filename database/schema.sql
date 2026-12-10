-- ============================================================================
-- SKEMA BASIS DATA SISTEM PENDETEKSI ANEMIA BERBASIS CITRA KONJUNGTIVA
-- Standard: PostgreSQL 14+
-- ============================================================================

-- Ekstensi untuk UUID
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 1. Tabel Pasien / Pengguna
CREATE TABLE IF NOT EXISTS patients (
    patient_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    national_id_hash VARCHAR(64), -- SHA-256 hash untuk privasi data medis
    gender VARCHAR(10) NOT NULL CHECK (gender IN ('male', 'female')),
    age INT NOT NULL CHECK (age >= 0 AND age <= 125),
    pregnancy_status BOOLEAN DEFAULT FALSE,
    notes TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Tabel Hasil Uji Laboratorium Darah (Ground Truth)
CREATE TABLE IF NOT EXISTS laboratory_ground_truth (
    lab_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    hb_level_lab NUMERIC(4,2) NOT NULL CHECK (hb_level_lab >= 2.0 AND hb_level_lab <= 25.0),
    rbc_count NUMERIC(5,2), -- Red Blood Cells (juta/uL)
    hematocrit NUMERIC(4,1), -- Persentase HCT (%)
    mcv NUMERIC(5,2), -- Mean Corpuscular Volume (fL)
    test_method VARCHAR(100) DEFAULT 'Automated Hematology Analyzer (Venous CBC)',
    facility_name VARCHAR(150),
    tested_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Tabel Penyimpanan & Metadata Citra Konjungtiva
CREATE TABLE IF NOT EXISTS conjunctiva_images (
    image_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID REFERENCES patients(patient_id) ON DELETE SET NULL,
    raw_image_path TEXT NOT NULL,
    roi_segmented_path TEXT,
    device_name VARCHAR(100),
    camera_sensor_info VARCHAR(100),
    ambient_lux NUMERIC(7,2),
    blur_score_laplacian NUMERIC(8,2),
    erythema_index NUMERIC(8,4),
    mean_lab_a NUMERIC(6,2),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 4. Tabel Riwayat Prediksi / Inferensi Model
CREATE TABLE IF NOT EXISTS model_inference_logs (
    inference_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    image_id UUID REFERENCES conjunctiva_images(image_id) ON DELETE CASCADE,
    model_version VARCHAR(50) NOT NULL,
    predicted_hb NUMERIC(4,2) NOT NULL,
    anemia_risk_level VARCHAR(20) NOT NULL CHECK (anemia_risk_level IN ('Normal', 'Mild', 'Moderate', 'Severe')),
    confidence_score NUMERIC(5,4) NOT NULL,
    who_threshold_applied NUMERIC(4,2) NOT NULL,
    execution_time_ms NUMERIC(7,2) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 5. Tabel Metrik & Benchmark Model per Evaluasi
CREATE TABLE IF NOT EXISTS model_benchmarks (
    benchmark_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version VARCHAR(50) NOT NULL,
    dataset_name VARCHAR(100) NOT NULL,
    mae_hb NUMERIC(5,3) NOT NULL,
    rmse_hb NUMERIC(5,3) NOT NULL,
    sensitivity NUMERIC(5,3) NOT NULL,
    specificity NUMERIC(5,3) NOT NULL,
    auc_roc NUMERIC(5,3) NOT NULL,
    evaluated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexing untuk query analitik cepat
CREATE INDEX IF NOT EXISTS idx_patients_gender ON patients(gender);
CREATE INDEX IF NOT EXISTS idx_lab_tested_at ON laboratory_ground_truth(tested_at);
CREATE INDEX IF NOT EXISTS idx_inference_created_at ON model_inference_logs(created_at);

