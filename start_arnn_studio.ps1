# ARNN Studio Launcher - PowerShell Version
# Starts backend Flask server and React frontend in separate windows

$ErrorActionPreference = "Stop"

# Configuration
$ROOT = $PSScriptRoot
$BACKEND_DIR = $ROOT
$FRONTEND_DIR = Join-Path $ROOT "react-app"

Write-Host "===========================================================" -ForegroundColor Cyan
Write-Host "        ARNN Studio - One-Click Launcher (PowerShell)      " -ForegroundColor Cyan
Write-Host "===========================================================" -ForegroundColor Cyan
Write-Host ""

# Check if conda is available
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: conda not found in PATH" -ForegroundColor Red
    Write-Host "Please run 'conda init powershell' first, then restart PowerShell" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Manual startup instructions:" -ForegroundColor Yellow
    Write-Host "  Terminal 1: cd '$BACKEND_DIR' ; `$env:KMP_DUPLICATE_LIB_OK='TRUE' ; python app.py" -ForegroundColor White
    Write-Host "  Terminal 2: cd '$FRONTEND_DIR' ; npm start" -ForegroundColor White
    Read-Host "Press Enter to exit"
    exit 1
}

# Check if package.json exists
if (-not (Test-Path (Join-Path $FRONTEND_DIR "package.json"))) {
    Write-Host "ERROR: package.json not found in react-app/" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "[1/4] Activating conda environment 'superposition'..." -ForegroundColor Yellow
try {
    conda activate superposition 2>&1 | Out-Null
} catch {
    Write-Host "WARNING: Direct conda activation failed (this is normal)" -ForegroundColor Yellow
}

Write-Host "[2/4] Starting Backend Server (Flask on port 5000)..." -ForegroundColor Yellow

# Start backend in new window
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "& {
        Set-Location '$BACKEND_DIR'
        Write-Host 'ARNN Backend Server' -ForegroundColor Green
        Write-Host '===================' -ForegroundColor Green
        Write-Host ''
        conda activate superposition
        `$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
        python app.py
    }"
)

Write-Host "[3/4] Starting Frontend Server (React on port 3000)..." -ForegroundColor Yellow

# Start frontend in new window
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "& {
        Set-Location '$FRONTEND_DIR'
        Write-Host 'ARNN Frontend Server' -ForegroundColor Cyan
        Write-Host '====================' -ForegroundColor Cyan
        Write-Host ''
        conda activate superposition
        npm start
    }"
)

Write-Host "[4/4] Waiting for servers to start..." -ForegroundColor Yellow
Start-Sleep -Seconds 8

Write-Host ""
Write-Host "===========================================================" -ForegroundColor Green
Write-Host "  ARNN Studio is starting up!                              " -ForegroundColor Green
Write-Host "===========================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Backend:  http://localhost:5000" -ForegroundColor White
Write-Host "Frontend: http://localhost:3000 (will open automatically)" -ForegroundColor White
Write-Host ""
Write-Host "Keep both terminal windows open while using the app." -ForegroundColor Yellow
Write-Host "To stop: Close both terminal windows or press Ctrl+C in each." -ForegroundColor Yellow
Write-Host ""

# Open browser after delay
Start-Sleep -Seconds 7
Start-Process "http://localhost:3000"

Write-Host "Done! Browser should open to the app." -ForegroundColor Green
Write-Host ""
Read-Host "Press Enter to close this launcher window"
