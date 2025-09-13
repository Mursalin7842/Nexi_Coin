#!/bin/bash
echo "Setting up Nexi Coin Risk Prediction environment..."
echo

echo "Creating virtual environment..."
python3 -m venv .venv
if [ $? -ne 0 ]; then
    echo "Error: Failed to create virtual environment"
    echo "Please ensure Python 3.8+ is installed"
    exit 1
fi

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Installing dependencies..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "Error: Failed to install dependencies"
    exit 1
fi

echo
echo "Setup complete!"
echo
echo "To start the application:"
echo "1. Run: python backend/app.py"
echo "2. In another terminal, run: python -m http.server 8000"
echo "3. Open your browser to: http://127.0.0.1:8000"
echo