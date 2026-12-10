# Launcher PowerShell untuk Anemia Eye Diagnostic Server
$ErrorActionPreference = "Continue"

Set-Location -Path $PSScriptRoot

Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host " MEMULAI SERVER DETEKSI ANEMIA KONJUNGTIVA (U-NET + CNN)" -ForegroundColor Cyan
Write-Host "====================================================================" -ForegroundColor Cyan

# 1. Cek apakah Python dapat dieksekusi
$hasPython = $false
try {
    $res = & python -c "exit(0)" 2>$null
    if ($LASTEXITCODE -eq 0) { $hasPython = $true }
} catch {}

if ($hasPython) {
    Write-Host "`n[✓] Menggunakan Python runtime..." -ForegroundColor Green
    & python run_server.py
    Exit 0
}

# 2. Cek apakah Node.js terpasang
$hasNode = $false
try {
    $nodeVer = & node -v 2>$null
    if ($LASTEXITCODE -eq 0) { $hasNode = $true }
} catch {}

if ($hasNode) {
    Write-Host "`n[INFO] Python belum terpasang. Menggunakan Node.js Engine (server.js)..." -ForegroundColor Yellow
    Write-Host "[✓] Membuka browser: http://localhost:8000/" -ForegroundColor Green
    Start-Process "http://localhost:8000/"
    & node server.js
    Exit 0
}

Write-Host "`n[ERROR] Python maupun Node.js belum terpasang di sistem Anda." -ForegroundColor Red
Write-Host "Silakan unduh Python dari https://www.python.org/ (centang 'Add Python to PATH')." -ForegroundColor Yellow
Read-Host "Tekan Enter untuk keluar..."
