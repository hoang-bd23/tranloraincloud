@echo off
echo ============================================
echo   LoRA Dataset Manager
echo ============================================
echo.

if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate.bat

echo Installing dependencies...
pip install -q -r requirements.txt

echo.
echo Starting server at http://localhost:5000
echo.
python app.py
pause
