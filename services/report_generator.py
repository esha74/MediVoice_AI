"""
services/report_generator.py

Orchestrator:
  text → symptom extraction (rule_engine)
       → Clinical rule-based diagnosis prediction (rule_engine)
       → treatment protocol lookup (medical_kb)
       → structured report

When a Gemini API key is provided all generation is delegated to Gemini.
The local path uses the pure-Python clinical rule engine (no ML/sklearn).
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

# ── Rule Engine + KB ──────────────────────────────────────────────────────────
from services.rule_engine import (
    predict as rule_predict,
    text_to_symptom_features,
    FEATURE_DISPLAY_NAMES,
    list_diagnoses,
)
from services.medical_kb import get_protocol


# ── Gemini system prompt (used when API key is configured) ────────────────────
_GEMINI_SYSTEM_PROMPT = """You are an expert medical documentation AI assistant with the knowledge of a senior general physician.
Analyse the patient's spoken symptom report and produce a structured clinical report.

RULES:
1. Extract patient name, age, gender if mentioned anywhere in the text.
2. Identify ALL symptoms described.
3. For combined symptom patterns (e.g. fever + cold + headache) provide a single
   combined primary diagnosis, NOT just the first symptom's diagnosis.
4. Provide 3–5 differential diagnoses with one-line clinical reasoning each.
5. Prescriptions must address EVERY symptom — not just the chief complaint.
6. Doctor notes must include clinical reasoning and specific red-flag signs to watch.

OUTPUT FORMAT — valid JSON, no markdown fences, no extra text:
{
  "patient_info":      {"name":"…","age":"…","gender":"…","date":"…"},
  "chief_complaint":   "…",
  "symptoms":          ["…"],
  "clinical_findings": "…",
  "diagnosis":         {"primary":"…","differential":["…"]},
  "investigations":    ["…"],
  "prescription":      [{"medicine":"…","dosage":"…","frequency":"…","duration":"…","instructions":"…"}],
  "advice":            ["…"],
  "follow_up":         "…",
  "doctor_notes":      "…"
}
Use "Not specified" for unknown strings, [] for unknown lists.
"""


# ── Patient-info extractor (regex, language-independent) ─────────────────────
def _extract_patient_info(text: str) -> dict[str, str]:
    """Extract name, age, gender from free-form text via regex."""
    info: dict[str, str] = {
        "name":   "Not specified",
        "age":    "Not specified",
        "gender": "Not specified",
        "date":   date.today().strftime("%B %d, %Y"),
    }

    # Age patterns
    for pat in [
        r"\b(?:i(?:'m| am)|my age is|age[d]?\s*[:=]?)\s*(\d{1,3})\s*(?:years?|yrs?)?\b",
        r"\b(\d{1,3})\s*[-–]?\s*(?:years?|yrs?)\s*[-–]?\s*old\b",
        r"\bage\s*[:=]?\s*(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:years?|yrs?)\b",
    ]:
        m = re.search(pat, text, re.IGNORECASE)
        if m and 1 <= int(m.group(1)) <= 120:
            info["age"] = f"{m.group(1)} years"
            break

    # Gender
    male_pattern   = r"\b(?:(?:i am|i'm)\s+a\s+(?:male|man|boy|gentleman)|(?:he|his)\s+(?:is|age)|male|man|boy)\b"
    female_pattern = r"\b(?:(?:i am|i'm)\s+a\s+(?:female|woman|girl|lady)|(?:she|her)\s+(?:is|age)|female|woman|girl)\b"
    if re.search(female_pattern, text, re.IGNORECASE):
        info["gender"] = "Female"
    elif re.search(male_pattern, text, re.IGNORECASE):
        info["gender"] = "Male"

    # Name: "my name is X", "patient name: X"
    nm = re.search(
        r"(?:my name is|patient(?:'s)? name(?:\s*is)?|name\s*[:=])\s*"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        text, re.IGNORECASE,
    )
    if nm:
        info["name"] = nm.group(1).strip().title()

    return info


# ── Service Class ─────────────────────────────────────────────────────────────
class ReportGeneratorService:
    """
    Generates structured medical reports from free-form transcription text.

    Two paths:
    - Gemini (if API key configured): full LLM-powered generation
    - Local rule engine (default): weighted clinical rules diagnosis +
      evidence-based KB treatment (no sklearn / ML required)
    """

    def __init__(self, api_key: str = ""):
        self._api_key    = api_key.strip()
        self._use_gemini = False

        if self._api_key in ("", "your_gemini_api_key_here"):
            print("[INFO] No valid GEMINI_API_KEY — using local clinical rule engine.")
            return

        try:
            import google.generativeai as genai  # type: ignore
            genai.configure(api_key=self._api_key)
            self._gemini_client = genai.GenerativeModel(
                model_name="gemini-1.5-flash",
                system_instruction=_GEMINI_SYSTEM_PROMPT,
            )
            self._use_gemini = True
            print("[OK] Gemini API connected — using cloud AI for report generation.")
        except Exception as exc:
            print(f"[WARN] Gemini init failed ({exc}) — falling back to local rule engine.")

    # ── Public ────────────────────────────────────────────────────────────────
    def generate(self, transcription: str) -> dict[str, Any]:
        """
        Convert transcription text → structured report dict.

        Also injects a private key '_ml_info' that the API layer extracts
        and returns separately (for the frontend feedback widget).
        """
        if self._use_gemini:
            try:
                return self._generate_with_gemini(transcription)
            except Exception as exc:
                print(f"[ERROR] Gemini generation failed: {exc}")
                if "API_KEY_INVALID" in str(exc) or "400" in str(exc):
                    print("[HINT] Gemini API key may be invalid — check .env")
                raise

        return self._generate_local(transcription)

    # Stub property for backward-compatibility with app.py health/stats endpoints
    @property
    def _ml_model(self):
        return _RuleEngineStub()

    # ── Gemini path ───────────────────────────────────────────────────────────
    def _generate_with_gemini(self, text: str) -> dict[str, Any]:
        import google.generativeai as genai  # type: ignore  # noqa: F401

        prompt = (
            f"Patient's spoken symptom report:\n\n{text}\n\n"
            "Generate the complete structured medical report JSON."
        )
        response = self._gemini_client.generate_content(prompt)
        raw = response.text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
        raw = re.sub(r"\s*```$",          "", raw, flags=re.MULTILINE)

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"(\{.*\})", raw, re.DOTALL)
            if m:
                return json.loads(m.group(1))
            raise RuntimeError("Gemini returned non-JSON output")

    # ── Local rule-engine path ────────────────────────────────────────────────
    def _generate_local(self, text: str) -> dict[str, Any]:
        """
        Full local pipeline:
          1. Extract patient info (regex)
          2. Detect symptoms from text (alias lookup → feature names)
          3. Clinical rule engine predicts diagnosis (weighted scoring)
          4. Knowledge base provides treatment protocol
          5. Assemble final report
        """
        # 1. Patient info
        patient_info = _extract_patient_info(text)

        # 2. Symptom feature detection
        symptom_features: list[str] = text_to_symptom_features(text)
        symptom_labels: list[str] = [
            FEATURE_DISPLAY_NAMES.get(f, f.replace("_", " ").title())
            for f in symptom_features
        ]

        # 3. Rule-engine diagnosis prediction
        result: dict[str, Any] = rule_predict(symptom_features)
        primary_dx: str   = result["primary"]
        confidence: float = result["confidence"]

        # 4. Treatment protocol from knowledge base
        protocol: dict = get_protocol(primary_dx)

        # 5. Differentials — ranked predictions from the rule engine
        differentials: list[str] = []
        for d in result.get("differentials", []):
            differentials.append(
                f"{d['diagnosis']}  (clinical confidence: {d['confidence']}%)"
            )

        # 6. Clinical findings
        age_note = (
            f" aged {patient_info['age']}"
            if patient_info["age"] != "Not specified" else ""
        )
        sym_summary = ", ".join(symptom_labels) if symptom_labels else "general complaints"
        clinical_findings = (
            f"Patient{age_note} presents with: {sym_summary}. "
            + protocol.get(
                "clinical_note",
                "Detailed physical examination required by attending physician."
            )
        )

        # 7. Doctor notes — include rule-engine confidence
        engine_tag = (
            f"[Clinical Rule Engine: {confidence:.1f}% confidence — no ML model required]  "
        )
        doctor_notes = engine_tag + protocol.get(
            "doctor_notes",
            "Preliminary report — review by a licensed physician is mandatory."
        )

        report = {
            "patient_info":      patient_info,
            "chief_complaint":   symptom_labels[0] if symptom_labels else "General complaint",
            "symptoms":          symptom_labels if symptom_labels else ["Not specified"],
            "clinical_findings": clinical_findings,
            "diagnosis": {
                "primary":      primary_dx,
                "differential": differentials,
            },
            "investigations": protocol["investigations"],
            "prescription":   protocol["prescription"],
            "advice":         protocol["advice"],
            "follow_up":      protocol["follow_up"],
            "doctor_notes":   doctor_notes,
            # Private field — stripped by API layer, sent as ml_info in response
            "_ml_info": {
                "symptoms_detected": symptom_features,
                "primary_diagnosis": primary_dx,
                "confidence":        confidence,
                "user_samples":      0,
                "model_active":      False,
                "engine":            "clinical_rule_engine",
                "known_diagnoses":   list_diagnoses(),
            },
        }
        return report


# ── Backward-compatibility stub ───────────────────────────────────────────────
class _RuleEngineStub:
    """
    Mimics the old SymptomMLModel public interface so that app.py endpoints
    (health, feedback, model/stats) do not raise AttributeErrors.
    """

    def stats(self) -> dict[str, Any]:
        return {
            "total_samples":    0,
            "seed_samples":     0,
            "user_samples":     0,
            "classes":          len(list_diagnoses()),
            "model_active":     True,   # rule engine is always active
            "engine":           "clinical_rule_engine",
            "known_diagnoses":  list_diagnoses(),
            "note": (
                "Running on pure-Python Clinical Rule Engine — "
                "no scikit-learn / ML model required. "
                "Accuracy is driven by evidence-based weighted symptom scoring."
            ),
        }

    def add_feedback(self, *args, **kwargs):
        """Feedback not applicable to rule engine (rules are deterministic)."""
        pass

    confirm_feedback = add_feedback
