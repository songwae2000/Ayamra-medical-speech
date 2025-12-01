"""
Helper script to properly save the fine-tuned Whisper model.
Run this if you've trained a model but haven't saved it with the weights.
"""

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

def save_model_from_checkpoint(checkpoint_path, output_path):
    """
    Load and save a model from a training checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint directory
        output_path: Path where to save the model
    """
    print(f"Loading model from: {checkpoint_path}")
    
    try:
        # Load the model
        model = WhisperForConditionalGeneration.from_pretrained(checkpoint_path)
        processor = WhisperProcessor.from_pretrained(checkpoint_path)
        
        print(f"Saving model to: {output_path}")
        
        # Save the model
        model.save_pretrained(output_path)
        processor.save_pretrained(output_path)
        
        print("[OK] Model saved successfully!")
        print(f"\nSaved files in {output_path}:")
        import os
        for file in os.listdir(output_path):
            print(f"  - {file}")
            
    except Exception as e:
        print(f"[ERROR] Failed to save model: {e}")
        print("\nMake sure you have:")
        print("1. Completed the training in the notebook")
        print("2. The checkpoint directory exists")
        print("3. All required model files are present")


if __name__ == "__main__":
    import sys
    
    print("="*60)
    print("WHISPER MODEL SAVER")
    print("="*60)
    
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    else:
        checkpoint_path = "../distil-whisper-afrispeech-twi"
    
    output_path = "../distil-whisper-afrispeech-twi/final"
    
    print(f"\nCheckpoint path: {checkpoint_path}")
    print(f"Output path: {output_path}")
    print("\nPress Enter to continue or Ctrl+C to cancel...")
    input()
    
    save_model_from_checkpoint(checkpoint_path, output_path)
