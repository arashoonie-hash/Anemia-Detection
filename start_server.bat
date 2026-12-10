@echo off
title Anemia Eye Diagnostic Server Launcher
cd /d "%~dp0"

echo ====================================================================
echo  MEMULAI SERVER DETEKSI ANEMIA KONJUNGTIVA (U-NET + CNN)
echo ====================================================================
echo.

rem 1. Coba verifikasi apakah Python terpasang dan dapat dijalankan
python -c "exit(0)" >nul 2>nul
if %errorlevel% equ 0 (
    echo [OK] Menggunakan Python runtime...
    python run_server.py
    goto end
)

rem 2. Coba periksa py launcher
py -c "exit(0)" >nul 2>nul
if %errorlevel% equ 0 (
    echo [OK] Menggunakan Python py runtime...
    py run_server.py
    goto end
)

rem 3. Jika Python belum terpasang, gunakan Node.js yang sudah terpasang di sistem
node -v >nul 2>nul
if %errorlevel% equ 0 (
    echo [INFO] Python belum terpasang di Windows Anda.
    echo [INFO] Menggunakan Node.js Engine (server.js) yang sudah aktif di PC Anda.
    echo.
    echo Membuka aplikasi di peramban web...
    start http://localhost:8000/
    node server.js
    goto end
)

rem 4. Jika keduanya tidak tersedia, beri instruksi jelas
echo [ERROR] Tidak ditemukan Python maupun Node.js di sistem Anda.
echo Silakan install Python dari: https://www.python.org/
echo (Pastikan centang opsi "Add Python to PATH" saat instalasi).
echo.
pause

:end
if %errorlevel% neq 0 (
    echo.
    echo [INFO] Server ditutup.
    pause
)
