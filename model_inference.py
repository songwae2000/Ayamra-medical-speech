"""
Model Inference Module
Handles loading the fine-tuned Whisper model and performing speech-to-text transcription.
Adapted from Fine_tuned_Whisper.ipynb
"""

import torch
import librosa
import numpy as np
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)
import os
import warnings

warnings.filterwarnings('ignore')


class WhisperTranscriber:
    """
    Wrapper class for Whisper model inference.
    Handles model loading and audio transcription.
    """

    def __init__(self, model_path, target_lang="English", device=None):
        """
        Initialize the Whisper transcriber.

        Args:
            model_path: Path to the saved model directory
            target_lang: Target language for transcription (default: "English")
            device: Device to run inference on (cuda/cpu). Auto-detected if None.
        """
        self.model_path = model_path
        self.target_lang = target_lang

        # Auto-detect device if not specified
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"[INFO] Loading model from: {model_path}")
        print(f"[INFO] Using device: {self.device}")

        # Load processor and model
        self._load_model()

    def _load_model(self):
        """Load the processor and model from the saved directory."""
        try:
            # Load processor (includes tokenizer and feature extractor)
            self.processor = WhisperProcessor.from_pretrained(self.model_path)

            # Load model - try to load from the model path first
            # If the model weights aren't there, fall back to the base model
            try:
                self.model = WhisperForConditionalGeneration.from_pretrained(self.model_path)
                print("[OK] Loaded fine-tuned model successfully")
            except Exception as e:
                print(f"[WARNING] Could not load fine-tuned model: {e}")
                print("[INFO] Falling back to base distil-whisper model...")

                # Fall back to base model
                base_model_id = "distil-whisper/distil-large-v2"
                self.model = WhisperForConditionalGeneration.from_pretrained(base_model_id)
                print("[OK] Loaded base model successfully")

            # Move model to device
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode

            print(f"[OK] Model ready for inference")
            print(f"    Vocabulary size: {len(self.processor.tokenizer):,}")
            print(f"    Sampling rate: {self.processor.feature_extractor.sampling_rate} Hz")

        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def transcribe(self, audio_input, sampling_rate=None):
        """
        Transcribe audio to text.

        Args:
            audio_input: Can be either:
                - Path to audio file (str)
                - Numpy array of audio samples
            sampling_rate: Sampling rate of the audio (required if audio_input is numpy array)

        Returns:
            str: Transcribed text
        """
        # Load audio if path is provided
        if isinstance(audio_input, str):
            if not os.path.exists(audio_input):
                raise FileNotFoundError(f"Audio file not found: {audio_input}")

            print(f"[INFO] Loading audio from: {audio_input}")
            audio_array, sampling_rate = librosa.load(audio_input, sr=None)
        else:
            audio_array = audio_input
            if sampling_rate is None:
                raise ValueError("sampling_rate must be provided when audio_input is a numpy array")

        # Resample to 16kHz if needed (Whisper's required sampling rate)
        target_sr = 16000
        if sampling_rate != target_sr:
            print(f"[INFO] Resampling from {sampling_rate}Hz to {target_sr}Hz")
            audio_array = librosa.resample(audio_array, orig_sr=sampling_rate, target_sr=target_sr)
            sampling_rate = target_sr

        # Extract features
        input_features = self.processor.feature_extractor(
            audio_array,
            sampling_rate=sampling_rate,
            return_tensors="pt"
        ).input_features.to(self.device)

        # Get decoder prompt IDs for the target language
        forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=self.target_lang,
            task="transcribe"
        )

        # Generate transcription
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_length=225,
            )

        # Decode the generated IDs to text
        transcription = self.processor.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        return transcription

    def transcribe_batch(self, audio_files):
        """
        Transcribe multiple audio files.

        Args:
            audio_files: List of paths to audio files

        Returns:
            list: List of transcriptions
        """
        transcriptions = []
        for audio_file in audio_files:
            try:
                transcription = self.transcribe(audio_file)
                transcriptions.append(transcription)
            except Exception as e:
                print(f"[ERROR] Failed to transcribe {audio_file}: {e}")
                transcriptions.append(f"[ERROR: {str(e)}]")

        return transcriptions


def get_transcriber(model_path="../distil-whisper-afrispeech-twi/final"):
    """
    Factory function to create and return a WhisperTranscriber instance.

    Args:
        model_path: Path to the model directory

    Returns:
        WhisperTranscriber: Initialized transcriber
    """
    return WhisperTranscriber(model_path)


if __name__ == "__main__":
    # Test the transcriber
    print("="*60)
    print("WHISPER TRANSCRIBER TEST")
    print("="*60)

    # Initialize transcriber
    transcriber = get_transcriber()

    print("\n[INFO] Transcriber ready!")
    print("[INFO] To use: transcriber.transcribe('path/to/audio.wav')")
