@echo off
echo.
echo ============================================
echo   MediVoice - Setup and Launch
echo ============================================
echo.

REM Create virtual environment if it doesn't exist
IF NOT EXIST "venv\" (
    echo [1/4] Creating virtual environment...
    python -m venv venv
) ELSE (
    echo [1/4] Virtual environment already exists.
)

echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo [3/4] Installing dependencies (this may take a few minutes)...
pip install -r requirements.txt

REM Create .env if it doesn't exist
IF NOT EXIST ".env" (
    echo [4/4] Creating .env from template...
    copy .env.example .env
    echo.
    echo  !! IMPORTANT: Edit .env and add your GEMINI_API_KEY !!
    echo  Get a free key at: https://aistudio.google.com/
    echo.
) ELSE (
    echo [4/4] .env already exists.
)

echo.
echo ============================================
echo   Starting MediVoice server...
echo   Open http://127.0.0.1:5000 in browser
echo ============================================
echo.
python app.py
pause
