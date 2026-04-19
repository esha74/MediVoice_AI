"""
Medical Voice-to-Report Generator
Main Flask application — rule-engine powered (no ML model required).
"""
import os
import json
import tempfile
import traceback
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

from services.transcription import TranscriptionService
from services.report_generator import ReportGeneratorService

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)

# ─── Service Initialization ───────────────────────────────────────────────────
whisper_model     = os.getenv("WHISPER_MODEL", "base")
transcription_service = TranscriptionService(model_size=whisper_model)
report_service        = ReportGeneratorService(api_key=os.getenv("GEMINI_API_KEY", ""))


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _split_report_and_ml(raw_report: dict) -> tuple[dict, dict]:
    """
    Pop the private '_ml_info' key from the report dict.
    Returns (clean_report, engine_info).
    """
    ml_info = raw_report.pop("_ml_info", {})
    return raw_report, ml_info


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    engine_stats = report_service._ml_model.stats()
    return jsonify({
        "status":            "ok",
        "whisper_model":     whisper_model,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()
                                  not in ("", "your_gemini_api_key_here")),
        "engine_stats":      engine_stats,
        "diagnosis_engine":  engine_stats.get("engine", "clinical_rule_engine"),
    })


@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    """Receive audio blob → return transcription text."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    suffix = Path(audio_file.filename or "audio.wav").suffix or ".webm"

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix, dir=UPLOAD_FOLDER, delete=False
        ) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        text = transcription_service.transcribe(tmp_path)
        os.unlink(tmp_path)
        return jsonify({"transcription": text})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/generate-report", methods=["POST"])
def generate_report():
    """Receive transcription text → return structured medical report + engine info."""
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "No transcription text provided"}), 400

    try:
        raw_report = report_service.generate(text)
        report, ml_info = _split_report_and_ml(raw_report)
        return jsonify({"report": report, "ml_info": ml_info})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/process-full", methods=["POST"])
def process_full():
    """End-to-end: audio → transcription → structured report."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    suffix = Path(audio_file.filename or "audio.wav").suffix or ".webm"

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix, dir=UPLOAD_FOLDER, delete=False
        ) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        transcription = transcription_service.transcribe(tmp_path)
        os.unlink(tmp_path)

        raw_report = report_service.generate(transcription)
        report, ml_info = _split_report_and_ml(raw_report)
        return jsonify({"transcription": transcription, "report": report, "ml_info": ml_info})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─── Feedback Endpoint (kept for API compatibility, no-op for rule engine) ────
@app.route("/api/feedback", methods=["POST"])
def feedback():
    """
    Feedback endpoint — kept for API compatibility.
    The Clinical Rule Engine does not require user feedback since
    its accuracy comes from expert-encoded clinical logic, not training data.
    """
    return jsonify({
        "success": True,
        "message": (
            "Thank you for your feedback! "
            "The system uses a Clinical Rule Engine rather than a trainable ML model. "
            "Diagnostic accuracy is maintained through evidence-based medical rules."
        ),
        "stats": report_service._ml_model.stats(),
    })


# ─── Engine Stats Endpoint ────────────────────────────────────────────────────
@app.route("/api/model/stats", methods=["GET"])
def model_stats():
    """Return current clinical rule engine statistics."""
    return jsonify(report_service._ml_model.stats())


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  MediVoice - Medical Voice-to-Report Generator")
    print("  Powered by Clinical Rule Engine (No ML model required)")
    print("=" * 60)
    print(f"[INFO] Whisper model   : {whisper_model}")
    print(f"[INFO] Gemini API      : {'configured' if os.getenv('GEMINI_API_KEY') else 'NOT SET — using rule engine'}")
    print(f"[INFO] Diagnosis engine: Clinical Rule Engine (pure Python, 17 conditions)")
    print("[INFO] Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=True, port=5000)
