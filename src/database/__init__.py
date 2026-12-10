"""
Modul Database ORM dan koneksi PostgreSQL/SQLite.
"""
from .session import Base, SessionLocal, engine, get_db
from .models import Patient, LaboratoryGroundTruth, ConjunctivaImage, ModelInferenceLog

# Inisialisasi tabel otomatis
Base.metadata.create_all(bind=engine)

__all__ = [
    "Base",
    "SessionLocal",
    "engine",
    "get_db",
    "Patient",
    "LaboratoryGroundTruth",
    "ConjunctivaImage",
    "ModelInferenceLog"
]

