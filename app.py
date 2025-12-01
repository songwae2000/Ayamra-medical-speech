"""
Flask Web Application for Whisper Speech-to-Text
Provides a web interface for recording/uploading audio and transcribing with the fine-tuned Whisper model.
"""

from flask import Flask, render_template, request, jsonify
import os
import tempfile
from werkzeug.utils import secure_filename
from model_inference import get_transcriber
import traceback

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Allowed audio file extensions
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a', 'flac', 'ogg', 'webm', 'aac'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize the Whisper transcriber
print("="*60)
print("INITIALIZING WHISPER TRANSCRIBER")
print("="*60)

# Path to the model (relative to this file)
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../distil-whisper-afrispeech-twi/final')

try:
    transcriber = get_transcriber(MODEL_PATH)
    print("[OK] Transcriber initialized successfully!")
except Exception as e:
    print(f"[ERROR] Failed to initialize transcriber: {e}")
    print("[INFO] The application will start but transcription will not work.")
    transcriber = None

print("="*60)


def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/transcribe', methods=['POST'])
def transcribe():
    """
    Handle audio transcription requests.

    Expects a POST request with an audio file in the 'audio' field.
    Returns JSON with the transcription or an error message.
    """
    try:
        # Check if transcriber is initialized
        if transcriber is None:
            return jsonify({
                'error': 'Model not loaded. Please check server logs for initialization errors.'
            }), 500

        # Check if audio file is present in request
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']

        # Check if a file was actually selected
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Validate file extension
        if not allowed_file(audio_file.filename):
            return jsonify({
                'error': f'Invalid file type. Allowed types: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400

        # Save the file temporarily
        filename = secure_filename(audio_file.filename)

        # Use a temporary file to avoid cluttering the uploads directory
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as temp_file:
            temp_path = temp_file.name
            audio_file.save(temp_path)

        try:
            # Transcribe the audio
            print(f"[INFO] Transcribing: {filename}")
            transcription_text = transcriber.transcribe(temp_path)
            print(f"[OK] Transcription complete: {transcription_text[:50]}...")

            return jsonify({
                'transcription': transcription_text,
                'filename': filename
            })

        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except Exception as e:
                print(f"[WARNING] Failed to delete temporary file: {e}")

    except Exception as e:
        print(f"[ERROR] Transcription failed: {e}")
        print(traceback.format_exc())
        return jsonify({
            'error': f'Transcription failed: {str(e)}'
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': transcriber is not None,
        'device': str(transcriber.device) if transcriber else 'N/A'
    })


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error."""
    return jsonify({
        'error': 'File too large. Maximum size is 50MB.'
    }), 413


@app.errorhandler(500)
def internal_error(error):
    """Handle internal server errors."""
    return jsonify({
        'error': 'Internal server error. Please try again.'
    }), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("STARTING FLASK SERVER")
    print("="*60)
    print("Access the application at: http://127.0.0.1:5001")
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")

    # Run the Flask app
    # Set debug=False in production
    app.run(host='0.0.0.0', port=5001, debug=True)
