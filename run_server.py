import sys
import os
import socket
from pathlib import Path

# Pastikan direktori saat ini ada di sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

def check_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Memeriksa apakah port sudah dipakai oleh proses lain."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0

def check_dependencies():
    """Memverifikasi dependensi krusial sebelum memulai server."""
    missing = []
    
    try:
        import fastapi
    except ImportError:
        missing.append("fastapi")
        
    try:
        import uvicorn
    except ImportError:
        missing.append("uvicorn")
        
    try:
        import cv2
    except ImportError:
        missing.append("opencv-python (cv2)")
        
    try:
        import torch
    except ImportError:
        missing.append("torch (PyTorch)")
        
    try:
        import torchvision
    except ImportError:
        missing.append("torchvision")

    if missing:
        print("\n" + "="*65)
        print(" [!] PERINGATAN: Dependensi berikut belum terpasang di sistem:")
        for pkg in missing:
            print(f"     - {pkg}")
        print("\n [>] Silakan jalankan perintah ini di terminal untuk menginstall:")
        print("     pip install -r requirements.txt")
        print("="*65 + "\n")
        return False
    return True

if __name__ == "__main__":
    print("\n" + "="*60)
    print("   SISTEM INSTRUMENTASI DETEKSI ANEMIA KONJUNGTIVA MATA")
    print("   Framework: U-Net + CNN Hybrid + Grad-CAM XAI + FastAPI")
    print("="*60)

    if not check_dependencies():
        print("[!] Melanjutkan percobaan menjalankan server...\n")

    port = 8000
    if check_port_in_use(port):
        print(f"[!] Port {port} sedang digunakan oleh aplikasi lain.")
        port = 8001
        print(f"[*] Mengalihkan otomatis ke port alternatif: {port}")

    print(f"\n[✓] Memulai Web Server pada: http://localhost:{port}")
    print(f"[✓] Dokumentasi Interaktif API: http://localhost:{port}/docs")
    print("[*] Tekan CTRL+C di terminal untuk menghentikan server.\n")

    try:
        import uvicorn
        uvicorn.run("src.api.main:app", host="0.0.0.0", port=port, reload=True)
    except Exception as e:
        print(f"\n[X] Terjadi kesalahan saat menjalankan server: {e}")
        print("\nTips Pemecahan Masalah:")
        print("1. Pastikan Anda menjalankan perintah dari root folder proyek:")
        print("   cd 'C:\\Users\\ASUS\\Documents\\INSTRUMENTASI PROJEK ANEMIA'")
        print("2. Jika 'uvicorn' tidak dikenali, jalankan via modul python:")
        print(f"   python -m uvicorn src.api.main:app --host 0.0.0.0 --port {port} --reload")
        print("3. Pastikan virtual environment telah diaktifkan jika menggunakan venv.")

