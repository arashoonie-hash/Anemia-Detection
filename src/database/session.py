import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from config import DATABASE_URL

# Engine & Session Setup
# Menggunakan SQLite fallback jika PostgreSQL belum aktif
effective_db_url = DATABASE_URL
if "postgresql" in effective_db_url:
    try:
        # Coba koneksi cepat
        engine = create_engine(effective_db_url, connect_args={"connect_timeout": 3})
        engine.connect()
    except Exception:
        # Fallback ke local SQLite untuk pengembangan offline
        db_path = os.path.join(os.path.dirname(__file__), "..", "..", "anemia_local.db")
        effective_db_url = f"sqlite:///{os.path.abspath(db_path)}"
        engine = create_engine(effective_db_url, connect_args={"check_same_thread": False})
else:
    engine = create_engine(effective_db_url)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    """Dependency injection session generator untuk FastAPI"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

