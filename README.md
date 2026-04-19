# 🏥 MediVoice – AI Medical Voice-to-Report Generator

> Convert a doctor's spoken notes into a **structured clinical report** in seconds — powered by **OpenAI Whisper** (speech recognition) and **Google Gemini** (AI report structuring).

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎙️ Live recording | Record directly from the microphone in the browser |
| 📁 File upload | Upload WAV / MP3 / WebM / M4A / FLAC |
| 🤖 Whisper STT | Accurate speech-to-text via OpenAI Whisper |
| 📋 Structured report | Patient Info · Symptoms · Diagnosis · Prescription · Advice |
| 🖨️ Print & Copy | Print the report or copy raw JSON |
| 🔌 Mock mode | Works without a Gemini key using a rule-based fallback |

---

## 🚀 Quick Start

### 1 — Clone / Open the project folder

```
cd "medicalreport(LLM Model)"
```

### 2 — Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** PyTorch is installed automatically. If you have an NVIDIA GPU, install the CUDA version of torch for much faster Whisper inference:
> `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118`

### 4 — Set up environment variables

```bash
copy .env.example .env       # Windows
# cp .env.example .env       # macOS / Linux
```

Edit `.env` and add your **Google Gemini API key** (free at https://aistudio.google.com/):

```
GEMINI_API_KEY=AIza...
WHISPER_MODEL=base
```

### 5 — Run the server

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 🎛️ Whisper Model Sizes

| Model | Size | Speed | Accuracy |
|---|---|---|---|
| `tiny`   | 39 MB  | Fastest | Basic |
| `base`   | 74 MB  | Fast    | Good ✅ (default) |
| `small`  | 244 MB | Medium  | Better |
| `medium` | 769 MB | Slow    | Great |
| `large`  | 1.5 GB | Slowest | Best |

Change `WHISPER_MODEL=small` in `.env` for better accuracy.

---

## 📁 Project Structure

```
medicalreport(LLM Model)/
├── app.py                     # Flask server (main entry point)
├── requirements.txt
├── .env.example
├── services/
│   ├── transcription.py       # Whisper wrapper
│   └── report_generator.py    # Gemini / mock report generator
├── frontend/
│   ├── index.html             # UI
│   ├── style.css              # Premium dark theme
│   └── app.js                 # Recording, upload, rendering
└── uploads/                   # Temp audio files (auto-created)
```

---

## 📝 Example

**Voice Input:**
> *"Patient is a 45-year-old male presenting with high fever of 102°F, persistent cough, and body aches for the past 3 days. Throat is red. Prescribe paracetamol 500mg three times a day and cetirizine 10mg at night for 5 days. Blood test recommended."*

**Generated Report:**

```json
{
  "patient_info": { "age": "45", "gender": "Male", ... },
  "chief_complaint": "High fever with cough",
  "symptoms": ["Fever", "Cough", "Body ache", "Sore throat"],
  "diagnosis": { "primary": "Viral Upper Respiratory Tract Infection" },
  "prescription": [
    { "medicine": "Paracetamol", "dosage": "500mg", "frequency": "3x daily", "duration": "5 days" },
    { "medicine": "Cetirizine",  "dosage": "10mg",  "frequency": "At night", "duration": "5 days" }
  ],
  "investigations": ["Complete Blood Count (CBC)"],
  ...
}
```

---

## ⚠️ Disclaimer

This tool is for **demonstration purposes only**. It is **not a substitute for professional medical advice**. Always consult a licensed healthcare provider.
