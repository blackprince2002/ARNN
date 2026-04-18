@echo off
setlocal EnableDelayedExpansion

:: Get the directory of this script
set "ROOT=%~dp0"
cd /d "%ROOT%"

:: Conda configuration
set "CONDA_BAT=A:\miniconda3\condabin\conda.bat"
if not exist "!CONDA_BAT!" set "CONDA_BAT=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not exist "!CONDA_BAT!" set "CONDA_BAT=%USERPROFILE%\anaconda3\condabin\conda.bat"

if not exist "!CONDA_BAT!" (
  echo [ERROR] Could not find conda.bat.
  echo Update CONDA_BAT path inside this file if your conda install is elsewhere.
  pause
  exit /b 1
)

if not exist "%ROOT%react-app\package.json" (
  echo [ERROR] Could not find React app at "%ROOT%react-app".
  pause
  exit /b 1
)

echo.
echo ========================================
echo   ARNN Studio Launcher
echo ========================================
echo.

echo [1/4] Starting ARNN Backend Server...
start "ARNN Backend" cmd /k "cd /d "%ROOT%" && set KMP_DUPLICATE_LIB_OK=TRUE && call "!CONDA_BAT!" activate superposition && python app.py"

timeout /t 2 /nobreak >nul

echo [2/4] Starting React Frontend Server...
start "ARNN Frontend" cmd /k "cd /d "%ROOT%react-app" && npm start"

echo [3/4] Waiting for services to initialize...
timeout /t 8 /nobreak >nul

echo [4/4] Opening browser...
start "" "http://localhost:3000"

echo.
echo ========================================
echo   Servers are running!
echo ========================================
echo   Backend:  http://localhost:5000
echo   Frontend: http://localhost:3000
echo.
echo Keep both terminal windows open.
echo Close this window to continue.
echo ========================================
echo.
pause
endlocal
