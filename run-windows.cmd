@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
start "" cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:7860"
.venv\Scripts\python.exe app.py
