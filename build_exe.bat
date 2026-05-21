@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -m venv .venv
)

echo Installing app dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo Installing build dependency...
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt

echo Building executable...
".venv\Scripts\pyinstaller.exe" --noconfirm --onefile --name FaceRecognitionSystem main.py

echo.
echo Build complete: dist\FaceRecognitionSystem.exe
pause
