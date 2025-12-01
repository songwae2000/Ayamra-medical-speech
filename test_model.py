"""
Quick test to verify the model loads correctly.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_inference import get_transcriber

print("="*60)
print("MODEL LOADING TEST")
print("="*60)

try:
    # Initialize transcriber
    MODEL_PATH = "../distil-whisper-afrispeech-twi/final"
    print(f"\n[INFO] Attempting to load model from: {MODEL_PATH}")

    transcriber = get_transcriber(MODEL_PATH)

    print("\n" + "="*60)
    print("✅ SUCCESS!")
    print("="*60)
    print("\nModel loaded successfully!")
    print(f"Device: {transcriber.device}")
    print(f"Model path: {transcriber.model_path}")
    print(f"Target language: {transcriber.target_lang}")

    print("\n[INFO] The Flask app is ready to use!")
    print("\nTo start the server, run:")
    print("  python app.py")
    print("\nOr:")
    print("  ./run.sh")

except Exception as e:
    print("\n" + "="*60)
    print("❌ ERROR")
    print("="*60)
    print(f"\nFailed to load model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
