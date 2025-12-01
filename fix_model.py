"""
Fix model by copying the trained weights to the correct location.
This script helps you properly set up the fine-tuned model for the Flask app.
"""

import os
import shutil
import sys

def check_and_fix_model():
    """Check for model weights and copy them to the correct location."""

    print("="*60)
    print("MODEL SETUP HELPER")
    print("="*60)

    # Paths
    parent_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(parent_dir)

    # Possible locations for the trained model weights
    root_safetensors = os.path.join(project_root, "model-001.safetensors")
    model_dir = os.path.join(project_root, "distil-whisper-afrispeech-twi")
    final_dir = os.path.join(model_dir, "final")

    print(f"\n[INFO] Checking for model files...")
    print(f"  Project root: {project_root}")
    print(f"  Model directory: {model_dir}")
    print(f"  Final directory: {final_dir}")

    # Check if model-001.safetensors exists in root
    if os.path.exists(root_safetensors):
        size_mb = os.path.getsize(root_safetensors) / (1024 * 1024)
        print(f"\n[FOUND] model-001.safetensors ({size_mb:.1f} MB)")

        # Check if it should be copied to final directory
        dest_path = os.path.join(final_dir, "model.safetensors")

        if os.path.exists(dest_path):
            print(f"[OK] Model already exists in final directory")
        else:
            print(f"\n[ACTION] Copying model to: {final_dir}")
            print(f"  This may take a moment (file is {size_mb:.1f} MB)...")

            response = input("\nProceed with copy? (yes/no): ")
            if response.lower() in ['yes', 'y']:
                try:
                    # Ensure directory exists
                    os.makedirs(final_dir, exist_ok=True)

                    # Copy the file
                    shutil.copy2(root_safetensors, dest_path)
                    print(f"[OK] Model copied successfully!")

                    # Verify
                    if os.path.exists(dest_path):
                        print(f"[OK] Verified: model.safetensors exists in final directory")
                        return True
                except Exception as e:
                    print(f"[ERROR] Failed to copy: {e}")
                    return False
            else:
                print("[CANCELLED] Model not copied")
                return False
    else:
        print(f"\n[NOT FOUND] model-001.safetensors not found at: {root_safetensors}")

    # Check for checkpoint directories
    print(f"\n[INFO] Checking for checkpoint directories...")
    if os.path.exists(model_dir):
        checkpoints = [d for d in os.listdir(model_dir)
                      if d.startswith('checkpoint-') and os.path.isdir(os.path.join(model_dir, d))]

        if checkpoints:
            print(f"[FOUND] {len(checkpoints)} checkpoint(s):")
            for cp in sorted(checkpoints):
                cp_path = os.path.join(model_dir, cp)
                # Check if it has model weights
                has_weights = any(f.endswith(('.safetensors', '.bin'))
                                for f in os.listdir(cp_path))
                status = "✓" if has_weights else "✗"
                print(f"  {status} {cp}")

            if checkpoints:
                print(f"\n[INFO] You can use the checkpoint directly by updating MODEL_PATH in app.py")
                print(f"       Example: MODEL_PATH = '../distil-whisper-afrispeech-twi/{checkpoints[-1]}'")

    # Check what's in final directory
    print(f"\n[INFO] Checking final directory contents...")
    if os.path.exists(final_dir):
        files = os.listdir(final_dir)
        has_config = 'config.json' in files
        has_weights = any(f.endswith(('.safetensors', '.bin')) for f in files)

        print(f"  Files: {len(files)}")
        print(f"  Config: {'✓' if has_config else '✗'}")
        print(f"  Weights: {'✓' if has_weights else '✗'}")

        if not has_weights:
            print(f"\n[WARNING] No model weights found in final directory!")
            print(f"[INFO] The following files are present:")
            for f in files:
                print(f"    - {f}")

    return False


def suggest_alternatives():
    """Suggest alternative solutions."""
    print("\n" + "="*60)
    print("ALTERNATIVE SOLUTIONS")
    print("="*60)

    print("\n1. USE A SMALLER MODEL FOR TESTING:")
    print("   Edit model_inference.py line 65 to use a smaller model:")
    print("   base_model_id = 'openai/whisper-tiny'  # Much faster download!")

    print("\n2. LOAD FROM NOTEBOOK:")
    print("   Run this in your Jupyter notebook:")
    print("   ```python")
    print("   from transformers import WhisperForConditionalGeneration, WhisperProcessor")
    print("   ")
    print("   # Load your trained model")
    print("   model = trainer.model  # If trainer still exists")
    print("   # OR reload from checkpoint")
    print("   # model = WhisperForConditionalGeneration.from_pretrained('./distil-whisper-afrispeech-twi/checkpoint-XXX')")
    print("   ")
    print("   # Save properly")
    print("   model.save_pretrained('./distil-whisper-afrispeech-twi/final')")
    print("   processor.save_pretrained('./distil-whisper-afrispeech-twi/final')")
    print("   ```")

    print("\n3. CHECK IF TRAINING SAVED CHECKPOINTS:")
    print("   Look for checkpoint directories in distil-whisper-afrispeech-twi/")
    print("   If found, update MODEL_PATH in app.py to point to the checkpoint")


if __name__ == "__main__":
    try:
        result = check_and_fix_model()

        if not result:
            suggest_alternatives()
        else:
            print("\n" + "="*60)
            print("SUCCESS!")
            print("="*60)
            print("\nYou can now run the Flask app:")
            print("  python app.py")
            print("\nOr:")
            print("  ./run.sh")

    except KeyboardInterrupt:
        print("\n\n[CANCELLED] Operation cancelled by user")
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
