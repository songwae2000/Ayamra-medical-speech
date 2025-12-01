# Ayamra Medical Speech Recognition System

A Flask-based web application for medical speech-to-text transcription, built for Ayamra Hospital Network. This system leverages a fine-tuned Distil-Whisper transformer model to convert dictated medical notes into text, helping doctors save time on documentation.

## Overview

Ayamra Hospital Network operates across major African cities and identified that doctors spend excessive time writing notes. This application addresses this challenge by providing an AI-powered speech recognition system specifically tuned for African-accented English speech.

## Key Features

- Real-time audio recording through web interface
- Transformer-based speech recognition (Distil-Whisper architecture)
- Fine-tuned on AfriSpeech-200 dataset for Twi-accented English
- 756 million parameters for state-of-the-art accuracy
- 19.75% Word Error Rate (80.25% accuracy)
- Modern, responsive user interface with animated background

## Technical Stack

- **Backend**: Flask (Python)
- **Model**: Distil-Whisper (distil-large-v2)
- **Frontend**: HTML5, CSS3, JavaScript (Canvas API for animations)
- **Audio Processing**: Librosa, SoundFile
- **ML Framework**: PyTorch, Transformers (Hugging Face)

## Project Structure

```
flask_app/
├── app.py                  # Main Flask application
├── model_inference.py      # Model loading and inference logic
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html         # Web interface
├── static/                # Static assets
└── uploads/               # Temporary audio storage
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Microphone (for audio recording)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd flask_app
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Ensure the model files are in place:
The fine-tuned model should be located at `../distil-whisper-afrispeech-twi/final/`

Required files:
- config.json
- generation_config.json
- preprocessor_config.json
- tokenizer_config.json
- vocab.json
- merges.txt
- model.safetensors (2.9GB)

## Usage

### Running the Application

Start the Flask server:
```bash
python app.py
```

The application will be available at `http://127.0.0.1:5001`

### Using the Web Interface

1. Open your browser and navigate to `http://127.0.0.1:5001`
2. Click the microphone button to start recording
3. Speak your medical notes clearly
4. Click stop when finished
5. Click "Transcribe Audio" to process the recording
6. View the transcription in the modal overlay

### Browser Requirements

- Modern browser (Chrome, Firefox, Edge - latest versions)
- Microphone permissions enabled
- HTTPS or localhost (required for MediaRecorder API)

## Model Information

### Architecture
- **Base Model**: Distil-Whisper (distil-large-v2)
- **Training Dataset**: AfriSpeech-200 (Twi-accented English subset)
- **Parameters**: 756,220,160 total parameters
- **Task**: Automatic Speech Recognition (ASR)

### Performance
- **Word Error Rate (WER)**: 19.75%
- **Accuracy**: 80.25%
- **Test Dataset**: 58 samples from AfriSpeech-200
- **Input Format**: 16kHz mono audio
- **Vocabulary Size**: 51,865 tokens

### Training Details
- Fine-tuned for 15 epochs
- Effective batch size: 32
- Learning rate: 5e-5
- Optimizer: AdamW with warmup

## API Endpoints

### GET /
Returns the main web interface.

### POST /transcribe
Transcribes an audio file.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: Audio file with key 'audio'

**Response:**
```json
{
  "transcription": "the transcribed text",
  "filename": "audio.wav"
}
```

**Error Response:**
```json
{
  "error": "Error message"
}
```

### GET /health
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu"
}
```

## Configuration

### Port Configuration
Default port: 5001 (configurable in `app.py`)

### Model Path
Default: `../distil-whisper-afrispeech-twi/final/`
Update `MODEL_PATH` in `app.py` to change.

### Debug Mode
Set `debug=False` in production (line 155 in `app.py`)

## Deployment Considerations

### Production Deployment
- Set `debug=False` in app.py
- Use a production WSGI server (Gunicorn, uWSGI)
- Configure HTTPS for secure microphone access
- Set up proper logging and monitoring
- Implement rate limiting for API endpoints

### Performance Optimization
- Use GPU for faster inference (CUDA-enabled device)
- Implement request queuing for concurrent users
- Cache model in memory
- Consider model quantization for reduced memory usage

## Troubleshooting

### Common Issues

**Microphone not working:**
- Check browser permissions for microphone access
- Ensure HTTPS or localhost is being used
- Verify microphone is connected and working

**Model not loading:**
- Verify model files exist in the correct directory
- Check model path configuration in app.py
- Ensure sufficient disk space and memory

**Slow transcription:**
- CPU inference is slower than GPU
- Consider using a smaller model for testing
- Check available system resources

## Development

### Adding New Features
The codebase is modular:
- Routes: `app.py`
- Model logic: `model_inference.py`
- Frontend: `templates/index.html`

### Testing
Run the test script to verify model loading:
```bash
python test_model.py
```

## Background: The Ayamra Challenge

Ayamra Hospital Network identified that doctors were spending excessive time on documentation, reducing their ability to focus on patient care. Traditional typing methods were time-consuming and inefficient compared to speech.

### Solution Approach

Following consultant recommendations, this system was built using:
1. **Transformer Architecture**: State-of-the-art neural network design
2. **Pretrained Models**: Leveraging Distil-Whisper base model
3. **Fine-tuning**: Adapted for African-accented English using AfriSpeech-200

This approach combines the efficiency of pretrained models with the specificity needed for the target user base.

## License

This project was developed as part of the Ayamra Hospital Network initiative to improve medical documentation efficiency.

## Acknowledgments

- OpenAI Whisper: Original model architecture
- Distil-Whisper: Efficient distilled version by Hugging Face
- AfriSpeech-200: Training dataset for African accents
- Hugging Face: Transformers library and model hosting
