"""
services/medical_kb.py

Medical Knowledge Base: diagnosis label → clinical treatment protocol.

This is reference/evidence-based data (like a formulary), NOT AI logic.
The ML model (ml_model.py) decides WHICH diagnosis fits the symptoms.
This module decides WHAT treatment follows from that diagnosis.
"""
from __future__ import annotations

# ── Treatment Protocols ───────────────────────────────────────────────────────
# Each key is a diagnosis label (must match values in ml_model.DIAGNOSES).
# Each value is a dict with: investigations, prescription, advice,
#                            follow_up, clinical_note, doctor_notes.

TREATMENT_PROTOCOLS: dict[str, dict] = {

    "Viral Upper Respiratory Tract Infection": {
        "investigations": [
            "Complete Blood Count (CBC)",
            "C-Reactive Protein (CRP)",
            "Erythrocyte Sedimentation Rate (ESR)",
            "Throat Swab Culture (if bacterial infection suspected)",
            "COVID-19 Rapid Antigen Test (to rule out)",
        ],
        "prescription": [
            {"medicine": "Paracetamol (Acetaminophen)", "dosage": "500 mg",
             "frequency": "Every 6 hours (max 4×/day)", "duration": "5 days",
             "instructions": "After meals; controls fever and headache"},
            {"medicine": "Cetirizine (Antihistamine)", "dosage": "10 mg",
             "frequency": "Once daily at bedtime", "duration": "5–7 days",
             "instructions": "For cold/runny nose; may cause drowsiness — avoid driving"},
            {"medicine": "Ambroxol + Guaifenesin Syrup (Expectorant)", "dosage": "10 ml",
             "frequency": "Three times daily", "duration": "5 days",
             "instructions": "After meals with warm water; loosens mucus"},
            {"medicine": "Vitamin C (Ascorbic Acid)", "dosage": "500 mg",
             "frequency": "Once daily", "duration": "7–10 days",
             "instructions": "After meals; supports immune recovery"},
        ],
        "advice": [
            "Drink 2–3 litres of warm fluids daily (water, herbal tea, warm soups).",
            "Complete bed rest for 2–3 days; avoid strenuous activity.",
            "Steam inhalation for 10 minutes twice daily to relieve congestion.",
            "Gargle with warm salt water (½ tsp salt in 200 ml) 3× daily.",
            "Avoid cold drinks, ice cream, and oily/fried foods.",
            "Keep warm; avoid exposure to cold drafts.",
            "Wash hands frequently to prevent spreading infection.",
        ],
        "follow_up": "Return in 3 days if symptoms persist or worsen. Seek immediate care if difficulty breathing, persistent high fever (>103°F / 39.4°C), or chest pain occurs.",
        "clinical_note": "Viral aetiology most likely. Antibiotics NOT indicated unless secondary bacterial infection (bacterial sinusitis, pneumonia) is confirmed.",
        "doctor_notes": "Monitor for secondary bacterial complications. If fever persists beyond 5 days or worsens after initial improvement, reassess and consider bacterial infection.",
    },

    "Influenza": {
        "investigations": [
            "Influenza Rapid Antigen Test (Flu A / Flu B)",
            "Complete Blood Count (CBC)",
            "C-Reactive Protein (CRP)",
            "COVID-19 Rapid Antigen Test (to rule out co-infection)",
        ],
        "prescription": [
            {"medicine": "Paracetamol (Acetaminophen)", "dosage": "500 mg",
             "frequency": "Every 6 hours", "duration": "5 days",
             "instructions": "After meals; for fever and body aches"},
            {"medicine": "Oseltamivir (Tamiflu)", "dosage": "75 mg",
             "frequency": "Twice daily", "duration": "5 days",
             "instructions": "Best within 48 hours of symptom onset; take after meals"},
            {"medicine": "Cetirizine", "dosage": "10 mg",
             "frequency": "Once daily at bedtime", "duration": "5 days",
             "instructions": "For upper respiratory symptoms"},
            {"medicine": "Vitamin C + Zinc", "dosage": "500 mg / 10 mg",
             "frequency": "Once daily", "duration": "7 days",
             "instructions": "Immune support; after meals"},
        ],
        "advice": [
            "Complete bed rest for minimum 3 days.",
            "Drink warm fluids frequently (ORS, warm soups, herbal teas).",
            "Isolation: avoid contact with others, especially elderly and immunocompromised.",
            "Monitor temperature every 6 hours.",
            "Wear a mask if you must interact with others.",
            "Seek emergency care if confusion, severe shortness of breath, or persistent chest pain occurs.",
            "Influenza vaccination recommended annually after recovery.",
        ],
        "follow_up": "Return in 2 days if no improvement or worsening. Seek emergency care if oxygen saturation (SpO2) drops below 95%.",
        "clinical_note": "Influenza: abrupt onset, severe myalgia, prominent fatigue distinguish it from common cold. Body aches more severe than in URTI.",
        "doctor_notes": "Antiviral therapy (Oseltamivir) most effective if started within 48 h. High-risk groups: elderly, pregnant, immunocompromised, asthma, cardiac disease. Monitor for pneumonia complication.",
    },

    "COVID-19 (Suspected)": {
        "investigations": [
            "COVID-19 RT-PCR Test (gold standard — confirm diagnosis)",
            "COVID-19 Rapid Antigen Test",
            "Complete Blood Count (CBC) with differential",
            "Chest X-Ray (if respiratory symptoms present)",
            "Pulse Oximetry (SpO2) — monitor continuously",
            "D-Dimer (if symptoms > 7 days)",
            "Ferritin, LDH, IL-6 (severity assessment)",
            "Liver and Kidney Function Tests",
        ],
        "prescription": [
            {"medicine": "Paracetamol (Acetaminophen)", "dosage": "500 mg",
             "frequency": "Every 6 hours", "duration": "5–7 days",
             "instructions": "After meals; fever management only — DO NOT use NSAIDs without advice"},
            {"medicine": "Vitamin C (Ascorbic Acid)", "dosage": "1000 mg",
             "frequency": "Once daily", "duration": "14 days",
             "instructions": "After meals; antioxidant and immune support"},
            {"medicine": "Vitamin D3", "dosage": "60,000 IU",
             "frequency": "Once weekly", "duration": "4 weeks",
             "instructions": "After fatty meal; immune modulation"},
            {"medicine": "Zinc Sulphate", "dosage": "50 mg",
             "frequency": "Once daily", "duration": "14 days",
             "instructions": "After meals; antiviral support"},
        ],
        "advice": [
            "Strict home isolation for minimum 7 days from symptom onset.",
            "Monitor SpO2 (oxygen saturation) twice daily — seek emergency if < 94%.",
            "Prone positioning (sleeping face-down) if any breathing difficulty.",
            "Stay well hydrated: 2–3 litres daily minimum.",
            "Notify all close contacts within 5 days for testing and quarantine.",
            "Do NOT take NSAIDs (ibuprofen, aspirin) without physician guidance.",
            "Monitor temperature morning and evening; report if > 103°F (39.4°C).",
        ],
        "follow_up": "Daily symptom monitoring for 10 days. Return IMMEDIATELY if SpO2 < 94%, severe breathlessness, persistent chest pain, confusion, or bluish lips/fingertips.",
        "clinical_note": "Anosmia/ageusia are highly specific for COVID-19. Diagnosis requires RT-PCR confirmation. Mild cases are managed at home; moderate/severe require hospitalisation.",
        "doctor_notes": "⚠️ HIGH PRIORITY. SpO2 < 94% = hospital admission. Consider antiviral therapy (Nirmatrelvir/Ritonavir or Remdesivir) if within 5 days of symptom onset in high-risk patients. Screen for 'happy hypoxia'.",
    },

    "Dengue Fever": {
        "investigations": [
            "Dengue NS1 Antigen Test (Day 1–5 of fever)",
            "Dengue IgM / IgG Antibody Test (Day 5+)",
            "Complete Blood Count (CBC) with Platelet Count — DAILY monitoring",
            "Haematocrit (PCV) — rising PCV indicates plasma leakage",
            "Liver Function Tests (SGOT/SGPT)",
        ],
        "prescription": [
            {"medicine": "Paracetamol (Acetaminophen)", "dosage": "500 mg",
             "frequency": "Every 6 hours (max 4×/day)", "duration": "Until fever resolves",
             "instructions": "ONLY safe antipyretic for dengue; AVOID Ibuprofen/Aspirin/NSAIDs — risk of haemorrhage"},
            {"medicine": "Oral Rehydration Salts (ORS)", "dosage": "1 sachet in 200 ml water",
             "frequency": "Drink 2–3 litres daily", "duration": "Until recovery",
             "instructions": "Maintains intravascular volume and prevents dengue shock"},
            {"medicine": "Papaya Leaf Extract (Carica papaya)", "dosage": "25 ml",
             "frequency": "Twice daily", "duration": "5–7 days",
             "instructions": "Adjunct — some evidence for platelet recovery; not proven as standalone"},
        ],
        "advice": [
            "⚠️ CRITICAL: Monitor platelet count DAILY. Hospitalise if platelets < 50,000/µL.",
            "ABSOLUTE bed rest.",
            "NEVER take Aspirin, Ibuprofen, Diclofenac, or any NSAID — risk of fatal haemorrhage.",
            "Watch for bleeding signs: gum bleeding, petechiae (pinpoint skin spots), black tarry stools, blood in urine.",
            "Drink minimum 3 litres of fluids daily (ORS, coconut water, glucose water, fruit juices).",
            "Use mosquito nets and insect repellent to prevent further bites.",
        ],
        "follow_up": "Daily platelet count. Hospital admission if platelets < 50,000 OR warning signs: abdominal pain/tenderness, persistent vomiting, mucosal bleeding, rapid breathing, lethargy.",
        "clinical_note": "Dengue WARNING signs: abdominal pain, persistent vomiting, mucosal bleeding, lethargy, liver enlargement, rising haematocrit with rapid platelet drop — hospitalise immediately.",
        "doctor_notes": "⚠️ CRITICAL: NSAIDs are contraindicated. Monitor for Dengue Haemorrhagic Fever (DHF) and Dengue Shock Syndrome (DSS). Thrombocytopaenia severity determines management. IV fluids only after plasma leakage is confirmed.",
    },

    "Malaria (Suspected)": {
        "investigations": [
            "Peripheral Blood Smear — thick and thin film (gold standard)",
            "Malaria Rapid Diagnostic Test (RDT) — Antigen Test",
            "Complete Blood Count (CBC)",
            "Liver Function Tests",
            "Renal Function Tests",
            "G6PD Enzyme Level (before Primaquine therapy)",
        ],
        "prescription": [
            {"medicine": "Artemether + Lumefantrine (Coartem)", "dosage": "4 tablets",
             "frequency": "Twice daily for 3 days", "duration": "3 days",
             "instructions": "Take with food or milk; complete FULL course even if feeling better"},
            {"medicine": "Paracetamol", "dosage": "500 mg",
             "frequency": "Every 6 hours as needed", "duration": "3–5 days",
             "instructions": "For fever and chills; after meals"},
            {"medicine": "ORS", "dosage": "1 sachet / 200 ml",
             "frequency": "Frequently throughout the day", "duration": "Until recovered",
             "instructions": "Prevents dehydration from fever and sweating"},
        ],
        "advice": [
            "Complete the full antimalarial course — stopping early causes drug resistance.",
            "Use insecticide-treated bed nets (ITNs) every night.",
            "Apply mosquito repellent (DEET-based) on exposed skin.",
            "Wear long-sleeved clothing at dusk and dawn.",
            "Eliminate stagnant water breeding sites around home.",
            "Seek emergency care if seizures, confusion, jaundice, or severe anaemia develops.",
        ],
        "follow_up": "Repeat peripheral blood smear in 3 days to confirm parasite clearance. Return immediately if high fever recurs, confusion, or jaundice appears.",
        "clinical_note": "Confirm species on blood smear — treatment varies. P. falciparum is potentially fatal if not treated promptly. Malaria is endemic in tropical/sub-tropical regions.",
        "doctor_notes": "Identify malaria species before definitive treatment. Falciparum malaria = medical emergency. Check G6PD before Primaquine (haemolysis risk in G6PD deficiency). Consider IV Artesunate for severe/cerebral malaria.",
    },

    "Acute Gastroenteritis": {
        "investigations": [
            "Stool Routine Examination and Microscopy",
            "Stool Culture and Sensitivity (if bloody diarrhoea or high fever)",
            "Serum Electrolytes (Sodium, Potassium, Chloride)",
            "Complete Blood Count (CBC)",
            "Renal Function Tests (if signs of dehydration)",
        ],
        "prescription": [
            {"medicine": "Oral Rehydration Salts (ORS)", "dosage": "1 sachet / 200 ml water",
             "frequency": "After every loose stool; target 2–3 litres/day",
             "duration": "Until diarrhoea resolves",
             "instructions": "Primary treatment — prevents dangerous dehydration"},
            {"medicine": "Probiotics (Lactobacillus acidophilus)", "dosage": "1 capsule",
             "frequency": "Twice daily", "duration": "5–7 days",
             "instructions": "After meals; restores healthy gut flora"},
            {"medicine": "Ondansetron (Zofran)", "dosage": "4 mg",
             "frequency": "Every 8 hours as needed", "duration": "2–3 days",
             "instructions": "For nausea/vomiting; 30 minutes before meals"},
            {"medicine": "Zinc Sulphate", "dosage": "20 mg",
             "frequency": "Once daily", "duration": "10 days",
             "instructions": "Reduces severity and duration of diarrhoea"},
        ],
        "advice": [
            "MAIN treatment is oral rehydration — sip ORS/coconut water/rice water frequently.",
            "Follow BRAT diet: Bananas, Rice, Applesauce, Toast until stools firm.",
            "Avoid dairy products, caffeine, alcohol, raw foods, and spicy meals.",
            "Strict hand hygiene: wash hands with soap before eating and after toilet.",
            "If vomiting: take small frequent sips (5 ml every 2–3 minutes) rather than large drinks.",
            "Seek emergency care if: no urine for 8+ hours, sunken eyes, extreme thirst, confusion, or blood in stool.",
        ],
        "follow_up": "Return in 2 days if not improving. Immediate care if unable to keep fluids down for >24 hours, signs of severe dehydration, or blood in stool.",
        "clinical_note": "Viral gastroenteritis (norovirus, rotavirus) is self-limiting — 3–7 days. Bacterial (Salmonella, Shigella, Campylobacter) may require antibiotics.",
        "doctor_notes": "Assess hydration: mild/moderate → oral ORS; severe (>10% weight loss, IV access required). Antibiotics ONLY if confirmed bacterial cause or immunocompromised. Metronidazole if suspected Giardia/amoeba.",
    },

    "Migraine": {
        "investigations": [
            "Blood Pressure Measurement",
            "Blood Glucose (to rule out hypoglycaemia)",
            "Complete Neurological Examination",
            "MRI Brain with contrast (if first severe headache, atypical features, or focal neurological signs)",
        ],
        "prescription": [
            {"medicine": "Sumatriptan (Triptan)", "dosage": "50 mg",
             "frequency": "At migraine onset; repeat after 2 hours if needed",
             "duration": "As needed (max 2 doses/24 hours)",
             "instructions": "Take at first sign of headache; do not use more than 10 days/month"},
            {"medicine": "Ibuprofen", "dosage": "400–600 mg",
             "frequency": "Every 8 hours as needed", "duration": "3–5 days",
             "instructions": "Take at onset with food; avoid on empty stomach"},
            {"medicine": "Domperidone (Anti-emetic)", "dosage": "10 mg",
             "frequency": "Three times daily before meals", "duration": "3–5 days",
             "instructions": "30 minutes before meals; relieves migraine-associated nausea"},
            {"medicine": "Metoclopramide (if severe nausea)", "dosage": "10 mg",
             "frequency": "Every 8 hours as needed", "duration": "2–3 days",
             "instructions": "For vomiting during attacks"},
        ],
        "advice": [
            "Identify and avoid personal migraine triggers (stress, bright light, certain foods, skipped meals, caffeine withdrawal).",
            "Rest in a quiet, completely dark room during attacks.",
            "Apply cold compress to forehead or back of neck.",
            "Maintain a regular sleep schedule (same time daily, 7–9 hours).",
            "Stay hydrated and do not skip meals.",
            "Practice stress-reduction techniques (yoga, mindfulness, progressive relaxation).",
            "Keep a migraine diary to track frequency, duration, and triggers.",
            "Consider prophylactic medication if migraines > 4 episodes/month.",
        ],
        "follow_up": "Review in 1–2 weeks. Seek EMERGENCY care immediately for 'thunderclap headache' (sudden, worst-ever, maximal at onset) — may indicate subarachnoid haemorrhage.",
        "clinical_note": "Classic migraine: unilateral, pulsating, moderate-to-severe, with photo/phonophobia, lasts 4–72 hours. Can be with or without aura.",
        "doctor_notes": "RED FLAG headaches: thunderclap onset, headache with fever/neck stiffness, progressive worsening, focal neurological deficit, new-onset in >50 years — URGENT CT/MRI. Consider prophylaxis (Propranolol, Amitriptyline, Topiramate) if frequent.",
    },

    "Tension Headache": {
        "investigations": [
            "Blood Pressure Measurement",
            "Blood Glucose",
            "Vision Assessment (screen for refractive error)",
        ],
        "prescription": [
            {"medicine": "Ibuprofen", "dosage": "400 mg",
             "frequency": "Every 8 hours as needed", "duration": "3–5 days",
             "instructions": "Take with food at first sign of headache"},
            {"medicine": "Paracetamol (Acetaminophen)", "dosage": "500 mg",
             "frequency": "Every 6–8 hours as needed", "duration": "3–5 days",
             "instructions": "Alternative if Ibuprofen not tolerated; after meals"},
        ],
        "advice": [
            "Identify stress triggers; practise relaxation (deep breathing, meditation, yoga).",
            "Follow the 20-20-20 rule for screen use: every 20 min, look 20 feet away for 20 seconds.",
            "Maintain good posture, especially at a workstation.",
            "Ensure 7–8 hours of quality sleep nightly.",
            "Stay hydrated — dehydration is a common trigger.",
            "Apply warm compress to neck and shoulder muscles.",
            "Limit pain medications to ≤10 days/month to prevent 'rebound headache' (MOH).",
        ],
        "follow_up": "Return if headaches increase in frequency or severity. Seek emergency care for sudden severe headache, headache with visual changes, weakness, or neck stiffness.",
        "clinical_note": "Tension headache: bilateral, pressing/tightening (non-pulsating), mild-to-moderate, not worsened by physical activity.",
        "doctor_notes": "Chronic tension headache (>15 days/month) may benefit from prophylaxis (Amitriptyline 10–25 mg nocte). Rule out medication-overuse headache (MOH). Physiotherapy for cervicogenic component.",
    },

    "Common Cold": {
        "investigations": [
            "Clinical diagnosis — investigations usually not required",
            "Throat Swab (if Group A Streptococcal pharyngitis suspected)",
            "COVID-19 Rapid Test (to rule out)",
        ],
        "prescription": [
            {"medicine": "Cetirizine (Non-sedating Antihistamine)", "dosage": "10 mg",
             "frequency": "Once daily at bedtime", "duration": "5–7 days",
             "instructions": "For runny nose and sneezing; may cause drowsiness"},
            {"medicine": "Xylometazoline Nasal Spray", "dosage": "2 sprays per nostril",
             "frequency": "Twice daily", "duration": "3–5 days (max 7 days)",
             "instructions": "Nasal congestion relief; do NOT use > 7 consecutive days (rebound congestion)"},
            {"medicine": "Vitamin C", "dosage": "500 mg",
             "frequency": "Once daily", "duration": "7 days",
             "instructions": "Immune support; after meals"},
        ],
        "advice": [
            "Common cold is self-limiting; usually resolves in 7–10 days without treatment.",
            "Drink warm fluids frequently (ginger tea, warm water with honey and lemon).",
            "Steam inhalation twice daily to clear congestion.",
            "Blow nose gently, one nostril at a time, to avoid ear complications.",
            "Keep warm; avoid cold air exposure.",
            "Wash hands frequently to prevent spreading to others.",
            "Avoid sharing utensils, towels, or personal items.",
        ],
        "follow_up": "No routine follow-up needed. Return if symptoms worsen after 7 days, fever develops, or sore throat is severe.",
        "clinical_note": "Common cold is caused by rhinovirus (most common), coronavirus, RSV. No antibiotic required. Symptomatic treatment only.",
        "doctor_notes": "Antibiotic NOT indicated for viral common cold. If symptoms persist > 10–14 days or worsen, consider bacterial sinusitis (antibiotic indicated). Decongestants should be used short-term only.",
    },

    "Acute Bronchitis": {
        "investigations": [
            "Chest X-Ray (to rule out pneumonia)",
            "Complete Blood Count (CBC)",
            "Sputum Culture (if productive cough with purulent sputum)",
            "Pulse Oximetry (SpO2 measurement)",
            "Peak Flow Rate (if asthma suspected)",
        ],
        "prescription": [
            {"medicine": "Ambroxol + Guaifenesin (Mucolytic / Expectorant)", "dosage": "30 mg / 100 mg",
             "frequency": "Three times daily", "duration": "7 days",
             "instructions": "After meals with warm water; thins and helps expel mucus"},
            {"medicine": "Salbutamol (Ventolin) Inhaler", "dosage": "2 puffs (200 mcg)",
             "frequency": "Every 4–6 hours as needed", "duration": "7 days",
             "instructions": "For bronchospasm/wheezing; use spacer device if available"},
            {"medicine": "Paracetamol", "dosage": "500 mg",
             "frequency": "Every 6 hours", "duration": "5 days",
             "instructions": "For associated fever; after meals"},
            {"medicine": "Dextromethorphan (Cough Suppressant)", "dosage": "15 mg",
             "frequency": "Every 6–8 hours", "duration": "5 days",
             "instructions": "For dry/irritating cough at night; do NOT use if cough is productive"},
        ],
        "advice": [
            "Steam inhalation 2–3 times daily to loosen airway secretions.",
            "Stay well hydrated (2–3 litres/day) — fluids thin mucus.",
            "Absolutely avoid smoking and second-hand smoke.",
            "Sleep with head elevated on an extra pillow.",
            "Cover nose and mouth with scarf outdoors in cold air.",
            "Avoid talking loudly or excessively for a few days.",
        ],
        "follow_up": "Return in 3–5 days if not improving. Seek urgent care if SpO2 < 95%, high fever (> 102°F), or worsening breathlessness.",
        "clinical_note": "Acute bronchitis is viral in 70–80% of cases. Antibiotics are NOT routinely indicated. Consider if purulent sputum, high fever, or Mycoplasma pneumoniae suspected.",
        "doctor_notes": "If recurrent bronchitis, investigate for asthma or COPD (spirometry). Azithromycin/Amoxicillin only if atypical or secondary bacterial infection confirmed. Persistent cough > 3 weeks — rule out pertussis or TB.",
    },

    "Community-Acquired Pneumonia": {
        "investigations": [
            "Chest X-Ray (PA + lateral) — URGENT",
            "Complete Blood Count (CBC) with differential",
            "C-Reactive Protein (CRP) or Procalcitonin",
            "Blood Cultures (2 sets before antibiotics)",
            "Sputum Gram Stain and Culture",
            "Pulse Oximetry (SpO2) — continuous",
            "Urea / BUN, Creatinine, Electrolytes",
            "Urinary Legionella and Pneumococcal Antigen",
        ],
        "prescription": [
            {"medicine": "Amoxicillin-Clavulanate (Augmentin)", "dosage": "625 mg",
             "frequency": "Three times daily", "duration": "7 days",
             "instructions": "After meals; covers Streptococcus pneumoniae and H. influenzae"},
            {"medicine": "Azithromycin (Macrolide)", "dosage": "500 mg",
             "frequency": "Once daily", "duration": "5 days",
             "instructions": "Covers atypical organisms (Mycoplasma, Chlamydia, Legionella); 1 h before meals"},
            {"medicine": "Paracetamol", "dosage": "500 mg",
             "frequency": "Every 6 hours", "duration": "5–7 days",
             "instructions": "Fever management; after meals"},
            {"medicine": "Guaifenesin (Expectorant)", "dosage": "400 mg",
             "frequency": "Every 4 hours", "duration": "7 days",
             "instructions": "Take with plenty of water to aid mucus clearance"},
        ],
        "advice": [
            "⚠️ Monitor SpO2 continuously — hospital admission if SpO2 < 92%.",
            "Complete the FULL antibiotic course even if feeling better.",
            "Bed rest with regular deep breathing and coughing exercises.",
            "Maintain 2–3 litres of fluid intake daily.",
            "Avoid smoking and alcohol completely during recovery.",
            "Consider pneumococcal and influenza vaccination after full recovery.",
        ],
        "follow_up": "Repeat chest X-ray in 4–6 weeks to confirm radiological resolution. Return IMMEDIATELY if SpO2 drops, confusion, high fever persists, or breathing worsens.",
        "clinical_note": "CURB-65 severity score: Confusion, Urea >7, RR >30, BP <90/60, Age ≥65 — score 2+ = consider hospitalisation.",
        "doctor_notes": "⚠️ URGENT CONDITION. SpO2 < 92% = ADMIT. Cover both typical (Streptococcus) and atypical (Mycoplasma, Legionella) pathogens. ICU if CURB-65 ≥3, sepsis, or bilateral involvement on X-ray.",
    },

    "Acute Sinusitis": {
        "investigations": [
            "Clinical diagnosis — X-Ray not routinely recommended",
            "Sinus X-Ray (Waters' view) if diagnosis uncertain",
            "CT Sinuses — for recurrent or complicated sinusitis",
            "Nasal Swab Culture (if bacterial infection suspected)",
        ],
        "prescription": [
            {"medicine": "Amoxicillin-Clavulanate", "dosage": "625 mg",
             "frequency": "Twice daily", "duration": "7–10 days",
             "instructions": "For bacterial sinusitis; after meals"},
            {"medicine": "Mometasone / Fluticasone Nasal Spray (Steroid)", "dosage": "2 sprays per nostril",
             "frequency": "Once daily (morning)", "duration": "2–4 weeks",
             "instructions": "Reduces sinus mucosal inflammation; use daily for full benefit"},
            {"medicine": "Xylometazoline Nasal Spray", "dosage": "2 sprays per nostril",
             "frequency": "Twice daily", "duration": "5 days (max 7 days)",
             "instructions": "Promotes sinus drainage; short-term only"},
            {"medicine": "Paracetamol", "dosage": "500 mg",
             "frequency": "Every 6 hours", "duration": "5–7 days",
             "instructions": "For facial pain and headache; after meals"},
        ],
        "advice": [
            "Steam inhalation with eucalyptus or menthol 3× daily for sinus drainage.",
            "Saline nasal irrigation (Neti pot or saline spray) twice daily.",
            "Stay well hydrated to thin sinus secretions.",
            "Apply warm compress to forehead and cheek area for 5–10 minutes.",
            "Sleep with head elevated (use an extra pillow).",
            "Avoid swimming pools and diving during active sinusitis.",
        ],
        "follow_up": "Return in 5–7 days if no improvement. Seek urgent care if severe facial swelling, visual changes, double vision, neck stiffness, or high fever.",
        "clinical_note": "Viral sinusitis resolves in 7–10 days without antibiotics. Bacterial sinusitis: symptoms > 10 days, or worsening after initial improvement, or unilateral severe facial pain.",
        "doctor_notes": "Complications include orbital cellulitis, cavernous sinus thrombosis, meningitis — refer URGENTLY if vision changes, proptosis, or meningeal signs. Recurrent sinusitis → ENT referral and CT.",
    },

    "Allergic Rhinitis": {
        "investigations": [
            "Skin Prick Test or Specific IgE RAST Panel (identifies allergens)",
            "Total Serum IgE Level",
            "Eosinophil Count (from CBC differential)",
            "Nasal Smear (eosinophils confirm allergic cause)",
        ],
        "prescription": [
            {"medicine": "Cetirizine (Non-sedating Antihistamine)", "dosage": "10 mg",
             "frequency": "Once daily (morning or evening)", "duration": "As long as exposure continues",
             "instructions": "Use consistently for full benefit; relatively non-sedating"},
            {"medicine": "Fluticasone Nasal Spray (Intranasal Steroid)", "dosage": "2 sprays per nostril",
             "frequency": "Once daily (morning)", "duration": "4–8 weeks minimum",
             "instructions": "Most effective treatment for allergic rhinitis; use daily for at least 2 weeks to see effect"},
            {"medicine": "Xylometazoline Nasal Spray", "dosage": "1 spray per nostril",
             "frequency": "Twice daily", "duration": "3–5 days ONLY",
             "instructions": "Short-term acute congestion relief; prolonged use causes rebound congestion"},
        ],
        "advice": [
            "Identify specific allergens (dust mites, pollen, pet dander, mold, cockroach) and minimise exposure.",
            "Use allergen-proof mattress and pillow encasements.",
            "Keep windows closed during high-pollen seasons; use air conditioning.",
            "Shower and change clothes after outdoor exposure to pollen.",
            "Use a HEPA air purifier in bedroom.",
            "Avoid outdoor activities between 5–10 AM (peak pollen hours).",
            "Consider allergen-specific immunotherapy (desensitisation) for long-term control.",
        ],
        "follow_up": "Review in 4–6 weeks to assess treatment response. Consider allergen testing and immunotherapy referral if symptoms are persistent or severe.",
        "clinical_note": "Allergic rhinitis: clear watery discharge, sneezing, nasal congestion WITHOUT fever. Distinguish from viral rhinitis (fever present) and vasomotor rhinitis (no allergen).",
        "doctor_notes": "Follow ARIA guidelines (Allergic Rhinitis and its Impact on Asthma): classify as intermittent/persistent, mild/moderate-severe. Step-up therapy if uncontrolled. Refer to allergist for immunotherapy consideration. Check for comorbid asthma.",
    },

    "Food Poisoning": {
        "investigations": [
            "Stool Culture (if bloody diarrhoea or high fever)",
            "Serum Electrolytes",
            "Complete Blood Count (CBC)",
            "Renal Function Tests (if severely dehydrated)",
        ],
        "prescription": [
            {"medicine": "ORS (Oral Rehydration Salts)", "dosage": "1 sachet / 200 ml water",
             "frequency": "After every episode; total 2–3 litres/day",
             "duration": "Until recovered",
             "instructions": "Primary treatment — replaces fluids and electrolytes"},
            {"medicine": "Ondansetron (Anti-emetic)", "dosage": "4 mg",
             "frequency": "Every 8 hours as needed", "duration": "1–2 days",
             "instructions": "For vomiting; ODT (orally disintegrating tablet) dissolves under tongue"},
            {"medicine": "Loperamide (if no fever / no blood in stool)", "dosage": "2 mg",
             "frequency": "After each loose stool (max 8 mg/day)", "duration": "2 days",
             "instructions": "Do NOT use if fever > 38.5°C or blood/mucus in stool"},
            {"medicine": "Probiotics", "dosage": "1 capsule",
             "frequency": "Twice daily", "duration": "5–7 days",
             "instructions": "After meals; restores gut microbiome"},
        ],
        "advice": [
            "Fast for 1–2 hours initially, then slowly sip ORS/clear fluids.",
            "Gradually reintroduce bland foods: rice, crackers, banana, dry toast.",
            "Avoid dairy, spicy foods, and raw foods for 48 hours after recovery.",
            "Immediately discard the suspected contaminated food.",
            "Wash hands with soap and water before all food handling.",
            "Report to health authorities if > 2 people are affected from the same food source.",
        ],
        "follow_up": "Usually resolves in 24–48 hours. Return if unable to keep fluids down for > 24 hours, bloody stool, high fever, or signs of severe dehydration.",
        "clinical_note": "Food poisoning: sudden onset within 1–72 hours of eating. Common pathogens: Staphylococcus aureus (1–6 h), Salmonella (6–24 h), E. coli (12–72 h), Campylobacter (2–5 days).",
        "doctor_notes": "IV fluids if severely dehydrated or unable to tolerate oral intake. Antibiotics (Ciprofloxacin/Azithromycin) only for confirmed bacterial cause, high fever, or immunocompromised patients. Report notifiable diseases.",
    },

    "Viral Fever (Undifferentiated)": {
        "investigations": [
            "Complete Blood Count (CBC) with differential",
            "Erythrocyte Sedimentation Rate (ESR)",
            "C-Reactive Protein (CRP)",
            "Peripheral Blood Smear (malaria, if endemic area)",
            "Dengue NS1 Antigen (if fever > 3 days or platelets declining)",
            "COVID-19 Rapid Antigen Test",
            "Widal Test (if fever > 5 days, suspect typhoid)",
            "Urine Routine (to rule out UTI)",
        ],
        "prescription": [
            {"medicine": "Paracetamol (Acetaminophen)", "dosage": "500 mg",
             "frequency": "Every 6 hours (max 4×/day)", "duration": "5 days or until fever resolves",
             "instructions": "After meals; primary antipyretic"},
            {"medicine": "ORS / Electrolyte Solution", "dosage": "As needed",
             "frequency": "Target 2–3 litres daily", "duration": "Until fever resolves",
             "instructions": "Replaces fluids and electrolytes lost through fever and sweating"},
            {"medicine": "Vitamin C", "dosage": "500 mg",
             "frequency": "Once daily", "duration": "7 days",
             "instructions": "Immune support; after meals"},
        ],
        "advice": [
            "Complete bed rest; do not return to work or school while febrile.",
            "Drink 2–3 litres of fluids daily (water, ORS, coconut water, fresh juices).",
            "Monitor temperature every 4–6 hours and record readings.",
            "Tepid sponging if temperature > 102°F (38.9°C) — do NOT use ice.",
            "Eat light, easily digestible foods (khichdi, soup, porridge).",
            "Avoid self-medicating with antibiotics without medical advice.",
        ],
        "follow_up": "Return in 3 days if fever persists. IMMEDIATE care if: temperature > 103°F not responding to paracetamol, skin rash, bleeding from any site, confusion, or difficulty breathing.",
        "clinical_note": "Viral fever is usually self-limiting (3–7 days). Extensive investigation not needed if fever clears within 3 days and patient looks well. Re-evaluate if fever persists.",
        "doctor_notes": "If fever > 5–7 days: exclude typhoid (Widal/ELISA), dengue (NS1+IgM), malaria (smear), COVID-19. Consider empirical antibiotic therapy if bacterial focus is identified on reassessment.",
    },

    "Otitis Media": {
        "investigations": [
            "Otoscopy — examination of tympanic membrane (red/bulging/perforated)",
            "Complete Blood Count (CBC)",
            "Tympanometry / Impedance Audiometry",
            "Ear Swab Culture and Sensitivity (if discharge present)",
            "Audiometry (if hearing loss suspected)",
        ],
        "prescription": [
            {"medicine": "Amoxicillin (First-line Antibiotic)", "dosage": "500 mg",
             "frequency": "Three times daily", "duration": "7 days (adults); 10 days (children)",
             "instructions": "Complete full course; most otitis media is caused by S. pneumoniae, H. influenzae"},
            {"medicine": "Ibuprofen", "dosage": "400 mg",
             "frequency": "Every 8 hours as needed", "duration": "5 days",
             "instructions": "Ear pain and inflammation reduction; after meals"},
            {"medicine": "Xylometazoline Nasal Spray", "dosage": "2 sprays per nostril",
             "frequency": "Twice daily", "duration": "5 days",
             "instructions": "Reduces eustachian tube oedema; helps middle ear drainage"},
            {"medicine": "Ciprofloxacin + Dexamethasone Ear Drops (if perforation/discharge)",
             "dosage": "4 drops", "frequency": "Twice daily", "duration": "7 days",
             "instructions": "Tilt head to side; keep ear up for 2 minutes after instillation"},
        ],
        "advice": [
            "Keep ears completely dry; avoid swimming and submerging ears in water.",
            "Do NOT insert anything into the ear (cotton buds, fingers, hair clips).",
            "Apply warm compress gently over the ear for pain relief.",
            "Blow nose gently — pinch one nostril at a time.",
            "Avoid flying until fully recovered (pressure changes worsen pain).",
            "Check hearing 4–6 weeks after recovery; audiometry if persistent hearing loss.",
        ],
        "follow_up": "Return in 2–3 days if pain not improving. Seek immediate care if facial weakness, increasing swelling over mastoid, worsening hearing loss, or high fever.",
        "clinical_note": "Acute otitis media: otalgia + conductive hearing loss + red/bulging/perforated tympanic membrane. Most common 2–6 years of age; uncommon in adults.",
        "doctor_notes": "Recurrent AOM (≥3 in 6 months, ≥4 in 12 months) → ENT referral for tympanostomy tube. Complication: mastoiditis (post-auricular swelling, anterior ear displacement) → urgent hospital referral.",
    },

    "General Illness": {
        "investigations": [
            "Complete Blood Count (CBC)",
            "Urinalysis (Urine Routine Examination)",
            "Blood Glucose — Fasting and Post-prandial",
            "Renal Function Tests (BUN, Creatinine)",
            "Liver Function Tests (SGOT, SGPT, Bilirubin)",
            "Thyroid Function Test (TSH) if fatigue/weakness prominent",
        ],
        "prescription": [
            {"medicine": "Paracetamol (Acetaminophen)", "dosage": "500 mg",
             "frequency": "Every 6–8 hours as needed", "duration": "3–5 days",
             "instructions": "For general pain and mild fever; after meals"},
            {"medicine": "Multivitamin + Mineral Supplement", "dosage": "1 tablet",
             "frequency": "Once daily after breakfast", "duration": "30 days",
             "instructions": "General nutrition support during illness recovery"},
        ],
        "advice": [
            "Rest adequately and stay well hydrated (2–3 litres/day).",
            "Eat balanced, nutritious meals rich in fruits and vegetables.",
            "Avoid self-medication without professional guidance.",
            "Maintain regular sleep schedule.",
            "Return for a thorough clinical examination and further workup.",
        ],
        "follow_up": "Schedule a comprehensive clinical evaluation. Further investigation and diagnosis determination pending physical examination by a qualified physician.",
        "clinical_note": "Insufficient symptom information for specific diagnosis. Comprehensive clinical history and examination required.",
        "doctor_notes": "This is a preliminary report only. A complete clinical evaluation is mandatory before prescribing. Adjust medications based on findings.",
    },
}


def get_protocol(diagnosis: str) -> dict:
    """
    Retrieve treatment protocol for a given diagnosis label.
    Falls back to 'General Illness' if not found in KB.
    Tries substring/partial matching before fallback.
    """
    if diagnosis in TREATMENT_PROTOCOLS:
        return TREATMENT_PROTOCOLS[diagnosis]

    # Partial match
    diag_lower = diagnosis.lower()
    for key in TREATMENT_PROTOCOLS:
        if key.lower() in diag_lower or diag_lower in key.lower():
            return TREATMENT_PROTOCOLS[key]

    return TREATMENT_PROTOCOLS["General Illness"]


def list_diagnoses() -> list[str]:
    """Return all diagnosis labels present in the knowledge base."""
    return sorted(TREATMENT_PROTOCOLS.keys())
