@echo off
cd /d "%~dp0"
set PORT=7861
set LEAF_MODEL_DIR=%~dp0models\trained
set LEAF_GATE_PATH=%~dp0models\leaf_gate\gate.npz
start "" cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:7861"
if exist "..\Python312\python.exe" (
  "..\Python312\python.exe" app.py
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" app.py
) else (
  py app.py
)

