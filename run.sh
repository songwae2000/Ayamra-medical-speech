#!/bin/bash

echo "======================================"
echo "Whisper Speech-to-Text Flask App"
echo "======================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "[INFO] Virtual environment not found. Creating one..."
    python3 -m venv venv
    echo "[OK] Virtual environment created"
fi

# Activate virtual environment
echo "[INFO] Activating virtual environment..."
source venv/bin/activate

# Check if requirements are installed
if [ ! -f "venv/.requirements_installed" ]; then
    echo "[INFO] Installing dependencies..."
    pip install -r requirements.txt
    touch venv/.requirements_installed
    echo "[OK] Dependencies installed"
else
    echo "[OK] Dependencies already installed"
fi

# Check if model exists
if [ ! -d "../distil-whisper-afrispeech-twi/final" ]; then
    echo ""
    echo "[WARNING] Model directory not found at ../distil-whisper-afrispeech-twi/final"
    echo "[INFO] The app will fall back to the base model on first run"
    echo ""
fi

# Run the Flask app
echo ""
echo "======================================"
echo "Starting Flask server..."
echo "======================================"
echo "Access the app at: http://localhost:5000"
echo "Press Ctrl+C to stop"
echo ""

python app.py
