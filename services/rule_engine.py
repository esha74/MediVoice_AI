"""
services/rule_engine.py

Clinical Rule Engine — NO ML/scikit-learn required.

Uses a medically-grounded weighted scoring system:
  - Each diagnosis has REQUIRED symptom patterns (knock-outs if absent)
  - POSITIVE weight symptoms that strongly push toward a diagnosis
  - NEGATIVE weight symptoms (exclusion criteria) that push AWAY from it
  - BONUS score for epidemiologically rare but pathognomonic symptom combos
  - Overall confidence derived from score normalisation

This replaces SymptomMLModel entirely.  The public API is identical so
report_generator.py requires minimal changes.

Accuracy characteristics
------------------------
- Specificity-first design: highly specific symptoms (anosmia/ageusia for
  COVID-19, ear pain for Otitis Media) trigger immediate high-confidence paths
- Differential diagnosis list is produced from the top-5 scored conditions
- No training data needed → no cold-start problem
- No external dependencies beyond the Python standard library
"""
from __future__ import annotations

from typing import Any

# ── Symptom Feature Space (25 binary features) ────────────────────────────────
SYMPTOM_FEATURES: list[str] = [
    "fever", "cold", "cough", "headache", "nausea", "vomiting",
    "diarrhea", "chest_pain", "shortness_of_breath", "fatigue",
    "body_ache", "sore_throat", "rash", "dizziness", "loss_of_taste",
    "loss_of_smell", "runny_nose", "sneezing", "chills", "congestion",
    "weakness", "abdominal_pain", "joint_pain", "back_pain", "ear_pain",
]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "fever":               "Fever",
    "cold":                "Cold",
    "cough":               "Cough",
    "headache":            "Headache",
    "nausea":              "Nausea",
    "vomiting":            "Vomiting",
    "diarrhea":            "Diarrhea",
    "chest_pain":          "Chest Pain",
    "shortness_of_breath": "Shortness of Breath",
    "fatigue":             "Fatigue",
    "body_ache":           "Body Ache",
    "sore_throat":         "Sore Throat",
    "rash":                "Skin Rash",
    "dizziness":           "Dizziness",
    "loss_of_taste":       "Loss of Taste",
    "loss_of_smell":       "Loss of Smell",
    "runny_nose":          "Runny Nose",
    "sneezing":            "Sneezing",
    "chills":              "Chills",
    "congestion":          "Nasal Congestion",
    "weakness":            "Weakness",
    "abdominal_pain":      "Abdominal Pain",
    "joint_pain":          "Joint Pain",
    "back_pain":           "Back Pain",
    "ear_pain":            "Ear Pain",
}

# ── Text → Feature Name Aliases ───────────────────────────────────────────────
SYMPTOM_ALIASES: dict[str, str] = {
    # fever
    "fever": "fever", "temperature": "fever", "febrile": "fever",
    "high temperature": "fever", "pyrexia": "fever", "high fever": "fever",
    # cold
    "cold": "cold", "flu-like": "cold", "flu like": "cold",
    # cough
    "cough": "cough", "coughing": "cough", "dry cough": "cough",
    "wet cough": "cough", "productive cough": "cough", "hacking cough": "cough",
    # headache
    "headache": "headache", "head pain": "headache", "head ache": "headache",
    "migraine": "headache", "cephalgia": "headache", "head is pounding": "headache",
    # nausea
    "nausea": "nausea", "nauseous": "nausea", "queasy": "nausea",
    "feel like vomiting": "nausea", "feeling sick": "nausea",
    # vomiting
    "vomiting": "vomiting", "vomit": "vomiting", "throwing up": "vomiting",
    "puking": "vomiting", "threw up": "vomiting",
    # diarrhea
    "diarrhea": "diarrhea", "diarrhoea": "diarrhea", "loose stools": "diarrhea",
    "loose motion": "diarrhea", "watery stool": "diarrhea", "loose motions": "diarrhea",
    # chest_pain
    "chest pain": "chest_pain", "chest tightness": "chest_pain",
    "chest pressure": "chest_pain", "chest ache": "chest_pain",
    # shortness_of_breath
    "shortness of breath": "shortness_of_breath", "breathlessness": "shortness_of_breath",
    "difficulty breathing": "shortness_of_breath", "dyspnea": "shortness_of_breath",
    "breathing difficulty": "shortness_of_breath", "hard to breathe": "shortness_of_breath",
    "can't breathe": "shortness_of_breath", "cannot breathe": "shortness_of_breath",
    # fatigue
    "fatigue": "fatigue", "tired": "fatigue", "tiredness": "fatigue",
    "exhausted": "fatigue", "lethargy": "fatigue", "lethargic": "fatigue",
    "no energy": "fatigue", "feeling tired": "fatigue",
    # body_ache
    "body ache": "body_ache", "body pain": "body_ache", "muscle pain": "body_ache",
    "myalgia": "body_ache", "muscle ache": "body_ache", "aches": "body_ache",
    "all over ache": "body_ache", "body hurts": "body_ache",
    # sore_throat
    "sore throat": "sore_throat", "throat pain": "sore_throat",
    "throat ache": "sore_throat", "pharyngitis": "sore_throat",
    "throat is sore": "sore_throat", "painful throat": "sore_throat",
    # rash
    "rash": "rash", "skin rash": "rash", "itching": "rash", "hives": "rash",
    "urticaria": "rash", "spots": "rash", "skin spots": "rash",
    # dizziness
    "dizziness": "dizziness", "dizzy": "dizziness", "vertigo": "dizziness",
    "lightheaded": "dizziness", "spinning": "dizziness", "feeling dizzy": "dizziness",
    # loss_of_taste
    "loss of taste": "loss_of_taste", "no taste": "loss_of_taste",
    "taste loss": "loss_of_taste", "ageusia": "loss_of_taste",
    "cannot taste": "loss_of_taste", "can't taste": "loss_of_taste",
    "lost taste": "loss_of_taste",
    # loss_of_smell
    "loss of smell": "loss_of_smell", "no smell": "loss_of_smell",
    "smell loss": "loss_of_smell", "anosmia": "loss_of_smell",
    "cannot smell": "loss_of_smell", "can't smell": "loss_of_smell",
    "lost smell": "loss_of_smell",
    # runny_nose
    "runny nose": "runny_nose", "rhinorrhea": "runny_nose",
    "running nose": "runny_nose", "nose running": "runny_nose",
    "nose is running": "runny_nose",
    # sneezing
    "sneezing": "sneezing", "sneeze": "sneezing", "sneezes": "sneezing",
    # chills
    "chills": "chills", "shivering": "chills", "rigors": "chills",
    "shiver": "chills", "feeling cold": "chills", "trembling": "chills",
    # congestion
    "congestion": "congestion", "nasal congestion": "congestion",
    "blocked nose": "congestion", "stuffy nose": "congestion",
    "nasal blockage": "congestion", "nose blocked": "congestion",
    # weakness
    "weakness": "weakness", "weak": "weakness", "no strength": "weakness",
    "feeling weak": "weakness",
    # abdominal_pain
    "abdominal pain": "abdominal_pain", "stomach pain": "abdominal_pain",
    "stomach ache": "abdominal_pain", "belly pain": "abdominal_pain",
    "cramps": "abdominal_pain", "tummy ache": "abdominal_pain",
    "stomach cramps": "abdominal_pain", "belly ache": "abdominal_pain",
    # joint_pain
    "joint pain": "joint_pain", "arthralgia": "joint_pain",
    "joint ache": "joint_pain", "arthritis": "joint_pain",
    "joints hurt": "joint_pain", "joint pains": "joint_pain",
    # back_pain
    "back pain": "back_pain", "backache": "back_pain",
    "lower back pain": "back_pain", "back ache": "back_pain",
    # ear_pain
    "ear pain": "ear_pain", "earache": "ear_pain", "ear ache": "ear_pain",
    "otalgia": "ear_pain", "ear hurts": "ear_pain",
}


def text_to_symptom_features(text: str) -> list[str]:
    """
    Parse free-form text and return a list of detected SYMPTOM_FEATURES names.
    Sorted longest-alias first to prevent substring collisions.
    """
    text_lower = text.lower()
    found: set[str] = set()
    for alias in sorted(SYMPTOM_ALIASES, key=len, reverse=True):
        if alias in text_lower:
            found.add(SYMPTOM_ALIASES[alias])
    return sorted(found)


# ── Clinical Rule Definitions ─────────────────────────────────────────────────
# Each condition is defined by:
#   required_any : at least ONE of these must be present (list-of-lists = OR groups)
#   positive     : {symptom: weight} — symptoms that increase score
#   negative     : {symptom: weight} — symptoms whose PRESENCE reduces score (exclusions)
#   combos       : [(symptom_set, bonus)] — extra bonus for specific co-occurrences
#   base_score   : starting score before weighting (accounts for base prevalence)

_RULES: dict[str, dict] = {

    # ── 1. COVID-19 ───────────────────────────────────────────────────────────
    "COVID-19 (Suspected)": {
        # Any ONE of these groups is enough to qualify for COVID evaluation
        "required_any": [
            ["loss_of_taste"],          # ageusia alone is pathognomonic
            ["loss_of_smell"],          # anosmia alone is pathognomonic
            ["fever", "cough"],         # classic respiratory path
        ],
        "positive": {
            "loss_of_taste":       15.0,   # pathognomonic — very high weight
            "loss_of_smell":       15.0,
            "fever":                3.0,
            "cough":                3.0,
            "fatigue":              2.0,
            "shortness_of_breath":  3.5,
            "headache":             1.5,
            "body_ache":            1.5,
            "diarrhea":             1.0,
            "chills":               1.0,
        },
        "negative": {
            "ear_pain":             3.0,   # points to otitis, not COVID
            "joint_pain":           3.0,   # points to dengue
            "sneezing":             3.0,   # points to allergic/cold
        },
        "combos": [
            ({"loss_of_taste", "loss_of_smell"}, 10.0),       # pathognomonic pair
            ({"loss_of_taste", "fever", "cough"}, 6.0),
            ({"loss_of_smell", "fever", "shortness_of_breath"}, 6.0),
            ({"loss_of_taste", "chills"}, 4.0),               # COVID can have chills
        ],
        "base_score": 0.0,
    },

    # ── 2. Influenza ──────────────────────────────────────────────────────────
    "Influenza": {
        "required_any": [["fever", "body_ache"], ["fever", "fatigue", "chills"]],
        "positive": {
            "fever":       4.0,
            "body_ache":   5.0,
            "fatigue":     3.5,
            "chills":      3.0,
            "headache":    2.0,
            "cough":       2.0,
            "sore_throat": 1.5,
            "weakness":    2.0,
            "cold":        1.5,
        },
        "negative": {
            "loss_of_taste":  4.0,   # COVID flag
            "loss_of_smell":  4.0,
            "joint_pain":     3.0,   # dengue flag
            "diarrhea":       2.0,
            "ear_pain":       2.0,
            "sneezing":       2.5,
        },
        "combos": [
            ({"fever", "body_ache", "fatigue"}, 4.0),
            ({"fever", "body_ache", "chills", "headache"}, 5.0),
        ],
        "base_score": 0.0,
    },

    # ── 3. Dengue Fever ───────────────────────────────────────────────────────
    "Dengue Fever": {
        "required_any": [["fever", "joint_pain"], ["fever", "rash"],
                         ["fever", "body_ache", "headache"]],
        "positive": {
            "fever":       4.0,
            "joint_pain":  6.0,
            "rash":        5.0,
            "body_ache":   3.5,
            "headache":    2.5,
            "fatigue":     2.0,
            "nausea":      2.0,
            "vomiting":    1.5,
            "weakness":    2.0,
        },
        "negative": {
            "loss_of_taste":  5.0,
            "loss_of_smell":  5.0,
            "chills":         2.0,   # shifts toward malaria
            "sneezing":       3.0,
            "runny_nose":     3.0,
            "ear_pain":       2.0,
        },
        "combos": [
            ({"fever", "joint_pain", "rash"}, 6.0),
            ({"fever", "joint_pain", "body_ache", "headache"}, 4.0),
        ],
        "base_score": 0.0,
    },

    # ── 4. Malaria ────────────────────────────────────────────────────────────
    "Malaria (Suspected)": {
        "required_any": [["fever", "chills"]],
        "positive": {
            "fever":       4.0,
            "chills":      7.0,
            "body_ache":   3.0,
            "headache":    2.5,
            "weakness":    2.5,
            "fatigue":     2.0,
            "nausea":      2.0,
            "vomiting":    1.5,
            "joint_pain":  1.5,
        },
        "negative": {
            "loss_of_taste":  12.0,   # loss of taste is COVID — strong exclude
            "loss_of_smell":  12.0,
            "rash":            2.0,   # dengue flag
            "sneezing":        3.0,
            "runny_nose":      3.0,
            "ear_pain":        2.0,
            "cough":           1.5,
        },
        "combos": [
            ({"fever", "chills", "body_ache"}, 5.0),
            ({"fever", "chills", "headache", "weakness"}, 4.0),
        ],
        "base_score": 0.0,
    },

    # ── 5. Community-Acquired Pneumonia ───────────────────────────────────────
    "Community-Acquired Pneumonia": {
        "required_any": [["fever", "cough", "shortness_of_breath"]],
        "positive": {
            "fever":               4.0,
            "cough":               4.0,
            "shortness_of_breath": 7.0,
            "chest_pain":          4.0,
            "fatigue":             2.5,
            "weakness":            2.0,
            "body_ache":           1.5,
            "chills":              2.0,
        },
        "negative": {
            "loss_of_taste":  3.0,
            "loss_of_smell":  3.0,
            "diarrhea":       2.0,
            "sneezing":       2.5,
            "runny_nose":     2.0,
            "ear_pain":       2.0,
        },
        "combos": [
            ({"fever", "cough", "shortness_of_breath", "chest_pain"}, 6.0),
            ({"fever", "cough", "shortness_of_breath", "fatigue"}, 4.0),
        ],
        "base_score": 0.0,
    },

    # ── 6. Acute Bronchitis ───────────────────────────────────────────────────
    "Acute Bronchitis": {
        "required_any": [["cough"]],
        "positive": {
            "cough":               5.0,
            "chest_pain":          4.0,
            "shortness_of_breath": 3.0,
            "fatigue":             2.5,
            "fever":               2.0,
            "sore_throat":         1.5,
            "weakness":            1.5,
        },
        "negative": {
            "loss_of_taste":  4.0,
            "loss_of_smell":  4.0,
            "joint_pain":     2.5,
            "rash":           2.5,
            "chills":         2.0,   # malaria flag
            "diarrhea":       2.0,
            "ear_pain":       2.0,
        },
        "combos": [
            ({"cough", "chest_pain", "fatigue"}, 4.0),
            ({"cough", "shortness_of_breath", "chest_pain"}, 3.0),
        ],
        "base_score": 0.0,
    },

    # ── 7. Viral URTI ─────────────────────────────────────────────────────────
    "Viral Upper Respiratory Tract Infection": {
        "required_any": [["fever", "cold"], ["fever", "sore_throat"],
                         ["fever", "cough", "runny_nose"]],
        "positive": {
            "fever":       4.0,
            "cold":        4.0,
            "sore_throat": 3.0,
            "cough":       2.5,
            "runny_nose":  2.0,
            "headache":    1.5,
            "fatigue":     1.5,
            "congestion":  1.5,
            "sneezing":    1.0,
            "body_ache":   1.0,
        },
        "negative": {
            "loss_of_taste":       4.0,
            "loss_of_smell":       4.0,
            "joint_pain":          3.0,
            "chills":              2.5,
            "rash":                2.5,
            "shortness_of_breath": 2.0,
            "ear_pain":            2.0,
        },
        "combos": [
            ({"fever", "cold", "sore_throat", "cough"}, 3.0),
            ({"fever", "cold", "runny_nose", "headache"}, 3.0),
        ],
        "base_score": 0.0,
    },

    # ── 8. Common Cold ────────────────────────────────────────────────────────
    "Common Cold": {
        "required_any": [["runny_nose", "sneezing"], ["cold", "congestion"],
                         ["runny_nose", "cold"]],
        "positive": {
            "runny_nose":  5.0,
            "sneezing":    5.0,
            "cold":        3.5,
            "congestion":  3.5,
            "sore_throat": 2.0,
            "cough":       1.5,
        },
        "negative": {
            "fever":               3.0,   # URTI if fever present
            "loss_of_taste":       5.0,
            "loss_of_smell":       5.0,
            "body_ache":           2.5,
            "joint_pain":          3.0,
            "chills":              3.0,
            "shortness_of_breath": 3.0,
            "ear_pain":            2.0,
        },
        "combos": [
            ({"runny_nose", "sneezing", "congestion"}, 4.0),
            ({"cold", "runny_nose", "sneezing", "sore_throat"}, 3.0),
        ],
        "base_score": 0.0,
    },

    # ── 9. Allergic Rhinitis ──────────────────────────────────────────────────
    "Allergic Rhinitis": {
        "required_any": [["sneezing", "runny_nose"], ["sneezing", "congestion"]],
        "positive": {
            "sneezing":    6.0,
            "runny_nose":  5.0,
            "congestion":  4.0,
            "rash":        2.0,
            "weakness":    1.0,
        },
        "negative": {
            "fever":       6.0,   # fever → NOT allergic, maybe URTI
            "loss_of_taste": 4.0,
            "loss_of_smell": 3.0,
            "body_ache":   3.0,
            "chills":      3.0,
            "joint_pain":  3.0,
            "ear_pain":    2.0,
        },
        "combos": [
            ({"sneezing", "runny_nose", "congestion"}, 5.0),
        ],
        "base_score": 0.0,
    },

    # ── 10. Acute Sinusitis ───────────────────────────────────────────────────
    "Acute Sinusitis": {
        "required_any": [["headache", "congestion"], ["headache", "cold", "congestion"]],
        "positive": {
            "headache":    5.0,
            "congestion":  5.0,
            "cold":        3.5,
            "runny_nose":  3.0,
            "sore_throat": 2.0,
            "fatigue":     1.5,
            "fever":       2.0,
        },
        "negative": {
            "loss_of_taste":       3.0,
            "loss_of_smell":       2.0,
            "body_ache":           2.0,
            "joint_pain":          3.0,
            "chills":              3.0,
            "shortness_of_breath": 3.0,
            "ear_pain":            1.5,
        },
        "combos": [
            ({"headache", "congestion", "cold", "runny_nose"}, 4.0),
            ({"headache", "congestion", "fever"}, 3.0),
        ],
        "base_score": 0.0,
    },

    # ── 11. Acute Gastroenteritis ─────────────────────────────────────────────
    "Acute Gastroenteritis": {
        "required_any": [["nausea", "diarrhea"], ["vomiting", "diarrhea"],
                         ["diarrhea", "abdominal_pain"]],
        "positive": {
            "diarrhea":      10.0,  # CRITICAL: Strongest indicator for GE
            "vomiting":      4.0,
            "nausea":        4.0,
            "abdominal_pain": 3.0,
            "fever":         2.0,
            "weakness":      2.0,
            "fatigue":       1.5,
        },
        "negative": {
            "loss_of_taste":       3.0,
            "cough":               2.0,
            "chest_pain":          3.0,
            "joint_pain":          2.0,
            "ear_pain":            2.0,
            "shortness_of_breath": 3.0,
        },
        "combos": [
            ({"nausea", "vomiting", "diarrhea"}, 6.0),
            ({"vomiting", "diarrhea", "abdominal_pain"}, 6.0),
        ],
        "base_score": 0.0,
    },

    # ── 12. Food Poisoning ────────────────────────────────────────────────────
    "Food Poisoning": {
        "required_any": [["vomiting", "nausea", "abdominal_pain"],
                         ["vomiting", "abdominal_pain"],
                         ["nausea", "abdominal_pain"]],
        "positive": {
            "vomiting":      8.0,
            "nausea":        6.0,
            "abdominal_pain": 8.0,
            "fever":         2.0,
            "weakness":      2.0,
        },
        "negative": {
            "diarrhea":            6.0,  # CRITICAL: Diarrhea pushes toward Gastroenteritis
            "loss_of_taste":       3.0,
            "cough":               2.0,
            "chest_pain":          3.0,
            "joint_pain":          2.0,
            "ear_pain":            2.0,
            "shortness_of_breath": 3.0,
        },
        "combos": [
            ({"vomiting", "nausea", "abdominal_pain"}, 8.0),
        ],
        "base_score": 0.0,
    },

    # ── 13. Migraine ──────────────────────────────────────────────────────────
    "Migraine": {
        "required_any": [["headache", "nausea"], ["headache", "dizziness"],
                         ["headache", "vomiting"]],
        "positive": {
            "headache":  6.0,
            "nausea":    5.0,
            "dizziness": 4.0,
            "vomiting":  3.0,
            "weakness":  2.0,
            "fatigue":   2.0,
        },
        "negative": {
            "fever":               4.0,
            "loss_of_taste":       3.0,
            "loss_of_smell":       3.0,
            "body_ache":           2.0,
            "joint_pain":          3.0,
            "cough":               2.0,
            "runny_nose":          2.0,
            "ear_pain":            2.0,
        },
        "combos": [
            ({"headache", "nausea", "dizziness"}, 5.0),
            ({"headache", "nausea", "vomiting"}, 4.0),
        ],
        "base_score": 0.0,
    },

    # ── 14. Tension Headache ──────────────────────────────────────────────────
    "Tension Headache": {
        "required_any": [["headache"]],
        "positive": {
            "headache":  6.0,
            "weakness":  2.0,
            "fatigue":   1.5,
            "back_pain": 1.5,
        },
        "negative": {
            "fever":               5.0,
            "nausea":              4.0,   # points to migraine
            "vomiting":            4.0,
            "dizziness":           3.0,
            "loss_of_taste":       5.0,
            "loss_of_smell":       5.0,
            "joint_pain":          2.5,
            "chills":              3.0,
            "shortness_of_breath": 3.0,
            "body_ache":           2.0,
        },
        "combos": [],
        "base_score": 0.0,
    },

    # ── 15. Otitis Media ──────────────────────────────────────────────────────
    "Otitis Media": {
        "required_any": [["ear_pain"]],
        "positive": {
            "ear_pain":  8.0,
            "fever":     3.0,
            "headache":  2.0,
            "fatigue":   1.5,
            "weakness":  1.0,
        },
        "negative": {
            "loss_of_taste":       4.0,
            "loss_of_smell":       4.0,
            "joint_pain":          3.0,
            "body_ache":           2.5,
            "chills":              2.0,
            "shortness_of_breath": 3.0,
            "diarrhea":            2.0,
        },
        "combos": [
            ({"ear_pain", "fever"}, 5.0),
            ({"ear_pain", "fever", "headache"}, 4.0),
        ],
        "base_score": 0.0,
    },

    # ── 16. Viral Fever (Undifferentiated) ────────────────────────────────────
    "Viral Fever (Undifferentiated)": {
        "required_any": [["fever"]],
        "positive": {
            "fever":    5.0,
            "headache": 2.0,
            "weakness": 2.0,
            "fatigue":  2.0,
            "chills":   2.0,
        },
        "negative": {
            "loss_of_taste":       5.0,  # → COVID
            "loss_of_smell":       5.0,
            "joint_pain":          4.0,  # → dengue
            "rash":                4.0,
            "body_ache":           3.0,  # → influenza
            "chills":              3.0,  # → malaria (handled in positive too)
            "cough":               2.0,
            "shortness_of_breath": 3.0,
            "diarrhea":            2.0,
            "ear_pain":            3.0,
        },
        "combos": [],
        "base_score": -3.0,  # slight penalty — prefer specific diagnoses
    },

    # ── 17. General Illness (catch-all) ───────────────────────────────────────
    "General Illness": {
        "required_any": [[]],  # empty → always eligible
        "positive": {
            "weakness":  2.0,
            "fatigue":   2.0,
            "back_pain": 2.0,
        },
        "negative": {},
        "combos": [],
        "base_score": -10.0,  # only wins if nothing else does
    },
}

# ── Scoring Engine ────────────────────────────────────────────────────────────

def _score_diagnosis(symptoms: set[str], rules: dict) -> float:
    """Compute a weighted clinical score for one diagnosis given present symptoms."""
    # Gate: required_any check — at least one group must be satisfied
    req_groups = rules["required_any"]
    if req_groups and req_groups[0]:  # non-empty required list
        satisfied = any(
            all(s in symptoms for s in group)
            for group in req_groups
        )
        if not satisfied:
            return -999.0  # absolutely eliminated

    score: float = rules["base_score"]

    # Positive weights
    for sym, weight in rules["positive"].items():
        if sym in symptoms:
            score += weight

    # Negative weights (exclusion criteria)
    for sym, weight in rules["negative"].items():
        if sym in symptoms:
            score -= weight

    # Combo bonuses
    for combo_set, bonus in rules.get("combos", []):
        if combo_set.issubset(symptoms):
            score += bonus

    return score


def predict(symptom_features: list[str]) -> dict[str, Any]:
    """
    Predict diagnosis from a list of detected feature names.

    Returns
    -------
    dict with keys:
        primary       – most likely diagnosis (str)
        confidence    – probability 0-100 (float)
        differentials – list of {diagnosis, confidence} dicts
        ml_active     – False (rule engine, not ML)
        user_samples  – 0 (no user samples in rule engine)
    """
    symptoms = set(symptom_features)

    # Score all diagnoses
    scores: dict[str, float] = {}
    for dx, rules in _RULES.items():
        scores[dx] = _score_diagnosis(symptoms, rules)

    # Filter out absolutely eliminated diagnoses (score == -999)
    eligible = {dx: sc for dx, sc in scores.items() if sc > -900}

    if not eligible:
        # Edge case: nothing matched at all
        return {
            "primary": "General Illness",
            "confidence": 50.0,
            "differentials": [],
            "ml_active": False,
            "user_samples": 0,
        }

    # Sort by score descending
    ranked = sorted(eligible.items(), key=lambda x: x[1], reverse=True)

    # Softmax-style confidence normalisation for top diagnoses
    top_scores = [sc for _, sc in ranked[:8]]
    # Shift scores to be non-negative before softmax
    min_sc = min(top_scores)
    shifted = [sc - min_sc for sc in top_scores]
    exp_sum = sum(_safe_exp(s) for s in shifted)
    confidences = [round(_safe_exp(s) / exp_sum * 100, 1) if exp_sum > 0 else 0
                   for s in shifted]

    primary_dx, _ = ranked[0]
    primary_conf = confidences[0]

    # Differentials: next 4 with confidence > 3%
    differentials = []
    for i, (dx, _) in enumerate(ranked[1:6], start=1):
        conf = confidences[i] if i < len(confidences) else 0.0
        if conf > 3.0:
            differentials.append({
                "diagnosis": dx,
                "confidence": conf,
            })

    return {
        "primary": primary_dx,
        "confidence": primary_conf,
        "differentials": differentials,
        "ml_active": False,
        "user_samples": 0,
    }


def _safe_exp(x: float, cap: float = 20.0) -> float:
    """Clamped exp to avoid overflow."""
    import math
    return math.exp(min(x, cap))


def list_diagnoses() -> list[str]:
    """Return all diagnosis labels handled by the rule engine."""
    return sorted(k for k in _RULES if k != "General Illness")
