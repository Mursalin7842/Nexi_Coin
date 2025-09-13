@echo off
echo Setting up Nexi Coin Risk Prediction environment...
echo.

echo Creating virtual environment...
python -m venv .venv
if errorlevel 1 (
    echo Error: Failed to create virtual environment
    echo Please ensure Python 3.8+ is installed
    pause
    exit /b 1
)

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Error: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo Setup complete!
echo.
echo To start the application:
echo 1. Run: python backend/app.py
echo 2. In another terminal, run: python -m http.server 8000
echo 3. Open your browser to: http://127.0.0.1:8000
echo.
pause