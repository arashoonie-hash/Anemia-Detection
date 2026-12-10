import uuid
from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from .session import Base

class Patient(Base):
    __tablename__ = "patients"

    patient_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    national_id_hash = Column(String(64), nullable=True)
    gender = Column(String(10), nullable=False)  # 'male' / 'female'
    age = Column(Integer, nullable=False)
    pregnancy_status = Column(Boolean, default=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relasi
    lab_tests = relationship("LaboratoryGroundTruth", back_populates="patient", cascade="all, delete-orphan")
    images = relationship("ConjunctivaImage", back_populates="patient")


class LaboratoryGroundTruth(Base):
    __tablename__ = "laboratory_ground_truth"

    lab_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    patient_id = Column(String(36), ForeignKey("patients.patient_id"), nullable=False)
    hb_level_lab = Column(Float, nullable=False)  # Nilai laboratorium (g/dL)
    rbc_count = Column(Float, nullable=True)
    hematocrit = Column(Float, nullable=True)
    mcv = Column(Float, nullable=True)
    test_method = Column(String(100), default="Automated Hematology Analyzer (Venous CBC)")
    facility_name = Column(String(150), nullable=True)
    tested_at = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="lab_tests")


class ConjunctivaImage(Base):
    __tablename__ = "conjunctiva_images"

    image_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    patient_id = Column(String(36), ForeignKey("patients.patient_id"), nullable=True)
    raw_image_path = Column(Text, nullable=False)
    roi_segmented_path = Column(Text, nullable=True)
    device_name = Column(String(100), nullable=True)
    blur_score_laplacian = Column(Float, nullable=True)
    erythema_index = Column(Float, nullable=True)
    mean_lab_a = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="images")
    inferences = relationship("ModelInferenceLog", back_populates="image", cascade="all, delete-orphan")


class ModelInferenceLog(Base):
    __tablename__ = "model_inference_logs"

    inference_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    image_id = Column(String(36), ForeignKey("conjunctiva_images.image_id"), nullable=False)
    model_version = Column(String(50), nullable=False)
    predicted_hb = Column(Float, nullable=False)
    anemia_risk_level = Column(String(20), nullable=False)  # Normal, Mild, Moderate, Severe
    confidence_score = Column(Float, nullable=False)
    who_threshold_applied = Column(Float, nullable=False)
    execution_time_ms = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    image = relationship("ConjunctivaImage", back_populates="inferences")

