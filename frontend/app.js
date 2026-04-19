/* ============================================================
   MediVoice – app.js
   Handles: recording, upload, transcription, report rendering
   ============================================================ */

const API = 'http://127.0.0.1:5000/api';

// ── DOM refs ─────────────────────────────────────────────────
const recordBtn          = document.getElementById('recordBtn');
const recordLabel        = document.getElementById('recordLabel');
const timerDisplay       = document.getElementById('timerDisplay');
const timerVal           = document.getElementById('timerVal');
const audioFile          = document.getElementById('audioFile');
const uploadArea         = document.getElementById('uploadArea');
const uploadLabel        = document.getElementById('uploadLabel');
const transcriptionText  = document.getElementById('transcriptionText');
const transcribeBtn      = document.getElementById('transcribeBtn');
const generateBtn        = document.getElementById('generateBtn');
const generateFromTextBtn= document.getElementById('generateFromTextBtn');
const reportCard         = document.getElementById('reportCard');
const loadingSkeleton    = document.getElementById('loadingSkeleton');
const emptyState         = document.getElementById('emptyState');
const reportContent      = document.getElementById('reportContent');
const reportActions      = document.getElementById('reportActions');
const printBtn           = document.getElementById('printBtn');
const copyBtn            = document.getElementById('copyBtn');
const apiStatus          = document.getElementById('apiStatus');
const visualizerCanvas   = document.getElementById('visualizer');
const ctx2d              = visualizerCanvas.getContext('2d');

// ── State ─────────────────────────────────────────────────────
let mediaRecorder = null;
let audioChunks   = [];
let recordingBlob = null;
let uploadedFile  = null;
let timerInterval = null;
let secondsElapsed= 0;
let audioCtx      = null;
let analyser      = null;
let animFrame     = null;
let currentReport = null;
let currentEngineInfo = null; // engine_info from last report response

// ── Health check ──────────────────────────────────────────────
(async () => {
  try {
    const res  = await fetch(`${API}/health`);
    const data = await res.json();
    const dot  = apiStatus.querySelector('.status-dot');
    const txt  = apiStatus.querySelector('.status-text');
    if (data.gemini_configured) {
      dot.className = 'status-dot ok';
      txt.textContent = `Whisper ${data.whisper_model} · Gemini ready`;
    } else {
      dot.className = 'status-dot ok';
      txt.textContent = `Whisper ${data.whisper_model} · Rule Engine active`;
    }
    if (data.engine_stats) updateEngineBadge(data.engine_stats);
  } catch {
    const dot = apiStatus.querySelector('.status-dot');
    const txt = apiStatus.querySelector('.status-text');
    dot.className = 'status-dot err';
    txt.textContent = 'Server offline';
  }
})();

// ── Recording ─────────────────────────────────────────────────
recordBtn.addEventListener('click', async () => {
  if (!mediaRecorder || mediaRecorder.state === 'inactive') {
    await startRecording();
  } else {
    stopRecording();
  }
});

async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

    audioCtx  = new AudioContext();
    analyser  = audioCtx.createAnalyser();
    const src = audioCtx.createMediaStreamSource(stream);
    src.connect(analyser);
    analyser.fftSize = 128;
    drawVisualizer();

    mediaRecorder = new MediaRecorder(stream);
    audioChunks   = [];
    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
    mediaRecorder.onstop = () => {
      recordingBlob = new Blob(audioChunks, { type: 'audio/webm' });
      recordingBlob._name = 'recording.webm';
      uploadedFile = null;
      uploadLabel.textContent  = 'Drop audio file or click to browse';
      updateButtonStates(true);
      cancelAnimationFrame(animFrame);
      clearVisualizer();
    };
    mediaRecorder.start();

    recordBtn.classList.add('recording');
    recordLabel.textContent = 'Stop Recording';
    timerDisplay.classList.remove('hidden');
    secondsElapsed = 0;
    timerVal.textContent = '0:00';
    timerInterval = setInterval(() => {
      secondsElapsed++;
      const m = Math.floor(secondsElapsed / 60);
      const s = secondsElapsed % 60;
      timerVal.textContent = `${m}:${s.toString().padStart(2,'0')}`;
    }, 1000);

  } catch (err) {
    showToast('Microphone access denied: ' + err.message, 'error');
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    mediaRecorder.stop();
    mediaRecorder.stream.getTracks().forEach(t => t.stop());
  }
  clearInterval(timerInterval);
  timerDisplay.classList.add('hidden');
  recordBtn.classList.remove('recording');
  recordLabel.textContent = 'Start Recording';
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
}

// ── Visualizer ────────────────────────────────────────────────
function drawVisualizer() {
  const bufLen = analyser.frequencyBinCount;
  const data   = new Uint8Array(bufLen);
  const W = visualizerCanvas.width;
  const H = visualizerCanvas.height;

  function frame() {
    animFrame = requestAnimationFrame(frame);
    analyser.getByteFrequencyData(data);
    ctx2d.clearRect(0, 0, W, H);
    const barW = (W / bufLen) * 2.5;
    let x = 0;
    for (let i = 0; i < bufLen; i++) {
      const barH = (data[i] / 255) * H;
      const hue  = 195 + (i / bufLen) * 60;          // cyan → blue
      ctx2d.fillStyle = `hsla(${hue},90%,65%,.85)`;
      ctx2d.fillRect(x, H - barH, barW, barH);
      x += barW + 1;
    }
  }
  frame();
}

function clearVisualizer() {
  ctx2d.clearRect(0, 0, visualizerCanvas.width, visualizerCanvas.height);
  // draw flat line
  ctx2d.strokeStyle = 'rgba(56,189,248,.2)';
  ctx2d.lineWidth   = 1;
  ctx2d.beginPath();
  ctx2d.moveTo(0, visualizerCanvas.height / 2);
  ctx2d.lineTo(visualizerCanvas.width, visualizerCanvas.height / 2);
  ctx2d.stroke();
}
clearVisualizer();

// ── File upload ───────────────────────────────────────────────
audioFile.addEventListener('change', e => {
  const file = e.target.files[0];
  if (!file) return;
  uploadedFile  = file;
  recordingBlob = null;
  uploadLabel.textContent = `📎 ${file.name}`;
  updateButtonStates(true);
});

uploadArea.addEventListener('dragover', e => { e.preventDefault(); uploadArea.classList.add('drag-over'); });
uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('drag-over'));
uploadArea.addEventListener('drop', e => {
  e.preventDefault();
  uploadArea.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('audio/')) {
    uploadedFile = file;
    recordingBlob = null;
    uploadLabel.textContent = `📎 ${file.name}`;
    updateButtonStates(true);
  }
});

// ── Transcription only ────────────────────────────────────────
transcribeBtn.addEventListener('click', async () => {
  const blob = getAudioBlob();
  if (!blob) return;
  setButtonLoading(transcribeBtn, 'Transcribing…');
  try {
    const fd = new FormData();
    fd.append('audio', blob, blob._name || 'audio.wav');
    const res  = await fetch(`${API}/transcribe`, { method: 'POST', body: fd });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    transcriptionText.value = data.transcription;
    showToast('Transcription complete!', 'success');
  } catch (err) {
    showToast('Transcription failed: ' + err.message, 'error');
  } finally {
    resetButton(transcribeBtn, 'Transcribe Only');
  }
});

// ── Full pipeline (audio → report) ───────────────────────────
generateBtn.addEventListener('click', async () => {
  const blob = getAudioBlob();
  if (!blob) return;
  showReportLoading();
  setButtonLoading(generateBtn, 'Processing…');
  try {
    const fd = new FormData();
    fd.append('audio', blob, blob._name || 'audio.wav');
    const res  = await fetch(`${API}/process-full`, { method: 'POST', body: fd });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    transcriptionText.value = data.transcription;
    renderReport(data.report);
    currentEngineInfo = data.ml_info || null;
    showToast('Report generated!', 'success');
  } catch (err) {
    hideReportLoading();
    showToast('Error: ' + err.message, 'error');
  } finally {
    resetButton(generateBtn, 'Generate Report');
  }
});

// ── From text ────────────────────────────────────────────────
generateFromTextBtn.addEventListener('click', async () => {
  const text = transcriptionText.value.trim();
  if (!text) { showToast('Please enter some text first.', 'info'); return; }
  showReportLoading();
  setButtonLoading(generateFromTextBtn, 'Generating…');
  try {
    const res  = await fetch(`${API}/generate-report`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderReport(data.report);
    currentEngineInfo = data.ml_info || null;
    showToast('Report generated!', 'success');
  } catch (err) {
    hideReportLoading();
    showToast('Error: ' + err.message, 'error');
  } finally {
    resetButton(generateFromTextBtn, 'Generate report from text above');
  }
});

// ── Print ─────────────────────────────────────────────────────
printBtn.addEventListener('click', () => window.print());

// ── Copy JSON ────────────────────────────────────────────────
copyBtn.addEventListener('click', async () => {
  if (!currentReport) return;
  await navigator.clipboard.writeText(JSON.stringify(currentReport, null, 2));
  showToast('JSON copied to clipboard!', 'success');
});

// ── Helpers ───────────────────────────────────────────────────
function getAudioBlob() {
  if (recordingBlob) return recordingBlob;
  if (uploadedFile)  return uploadedFile;
  showToast('Please record or upload audio first.', 'info');
  return null;
}

function updateButtonStates(hasAudio) {
  transcribeBtn.disabled = !hasAudio;
  generateBtn.disabled   = !hasAudio;
}

function setButtonLoading(btn, label) {
  btn.disabled = true;
  btn._origText = btn.querySelector('span') ? btn.innerHTML : btn.textContent;
  btn.innerHTML = `<svg class="btn-icon spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
    <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
  </svg> <span>${label}</span>`;
}

function resetButton(btn, label) {
  btn.disabled = false;
  btn.textContent = label;
}

function showReportLoading() {
  emptyState.classList.add('hidden');
  reportContent.classList.add('hidden');
  reportActions.classList.add('hidden');
  loadingSkeleton.classList.remove('hidden');
}

function hideReportLoading() {
  loadingSkeleton.classList.add('hidden');
  emptyState.classList.remove('hidden');
}

// ── Report Renderer ──────────────────────────────────────────
function renderReport(report) {
  currentReport = report;
  loadingSkeleton.classList.add('hidden');
  emptyState.classList.add('hidden');
  reportContent.innerHTML = '';

  const sections = [];

  // 1. Patient Info
  const pi = report.patient_info || {};
  sections.push({
    cls: 'sec-info', icon: '👤', title: 'Patient Information',
    html: `<div class="info-grid">
      ${infoItem('Name',   pi.name   || 'N/A')}
      ${infoItem('Age',    pi.age    || 'N/A')}
      ${infoItem('Gender', pi.gender || 'N/A')}
      ${infoItem('Date',   pi.date   || 'N/A')}
    </div>`,
  });

  // 2. Chief Complaint
  if (report.chief_complaint) {
    sections.push({
      cls: 'sec-info', icon: '💬', title: 'Chief Complaint',
      html: `<span class="complaint-pill">${esc(report.chief_complaint)}</span>`,
    });
  }

  // 3. Symptoms
  const symptoms = report.symptoms || [];
  sections.push({
    cls: 'sec-symp', icon: '🌡️', title: 'Symptoms',
    html: symptoms.length
      ? `<div class="tag-list">${symptoms.map(s => `<span class="tag tag-symptom">${esc(s)}</span>`).join('')}</div>`
      : '<p class="plain-text">None specified</p>',
  });

  // 4. Clinical Findings
  if (report.clinical_findings) {
    sections.push({
      cls: 'sec-symp', icon: '🔬', title: 'Clinical Findings',
      html: `<p class="plain-text">${esc(report.clinical_findings)}</p>`,
    });
  }

  // 5. Diagnosis
  const diag = report.diagnosis || {};
  sections.push({
    cls: 'sec-diag', icon: '🩺', title: 'Diagnosis',
    html: `
      <p class="diag-primary">${esc(diag.primary || 'Not specified')}</p>
      ${(diag.differential || []).length ? `
        <p class="info-label" style="margin-bottom:8px">Differential</p>
        <div class="diag-diff-wrap">
          ${diag.differential.map(d => `<span class="tag tag-diff">${esc(d)}</span>`).join('')}
        </div>` : ''}`,
  });

  // 6. Investigations
  const inv = report.investigations || [];
  if (inv.length) {
    sections.push({
      cls: 'sec-inv', icon: '🧪', title: 'Investigations',
      html: `<div class="tag-list">${inv.map(i => `<span class="tag tag-invest">${esc(i)}</span>`).join('')}</div>`,
    });
  }

  // 7. Prescription
  const rx = report.prescription || [];
  sections.push({
    cls: 'sec-rx', icon: '💊', title: 'Prescription',
    html: rx.length ? `
      <table class="rx-table">
        <thead>
          <tr>
            <th>Medicine</th><th>Dosage</th><th>Frequency</th><th>Duration</th>
          </tr>
        </thead>
        <tbody>
          ${rx.map(r => `
            <tr>
              <td><span class="rx-med">${esc(r.medicine)}</span>
                  ${r.instructions ? `<div class="rx-note">${esc(r.instructions)}</div>` : ''}</td>
              <td>${esc(r.dosage)}</td>
              <td>${esc(r.frequency)}</td>
              <td>${esc(r.duration)}</td>
            </tr>`).join('')}
        </tbody>
      </table>` : '<p class="plain-text">No prescription specified</p>',
  });

  // 8. Advice
  const advice = report.advice || [];
  if (advice.length) {
    sections.push({
      cls: 'sec-adv', icon: '📋', title: 'Advice & Follow-up',
      html: `<div class="tag-list">${advice.map(a => `<span class="tag tag-advice">${esc(a)}</span>`).join('')}</div>
        ${report.follow_up ? `<p class="plain-text" style="margin-top:12px;border-top:1px solid rgba(255,255,255,.05);padding-top:12px">
          <strong>Follow-up:</strong> ${esc(report.follow_up)}</p>` : ''}`,
    });
  }

  // 9. Doctor Notes
  if (report.doctor_notes && report.doctor_notes !== 'Not specified') {
    sections.push({
      cls: 'sec-note', icon: '📝', title: 'Doctor Notes',
      html: `<p class="plain-text">${esc(report.doctor_notes)}</p>`,
    });
  }

  // Build DOM
  sections.forEach((sec, i) => {
    const div = document.createElement('div');
    div.className = `report-section ${sec.cls}`;
    div.style.animationDelay = `${i * 60}ms`;
    div.innerHTML = `
      <div class="rs-header">
        <span class="rs-badge">${sec.icon}</span>
        <span class="rs-title">${sec.title}</span>
      </div>
      ${sec.html}`;
    reportContent.appendChild(div);
    div.style.opacity = '0';
    div.style.transform = 'translateY(12px)';
    div.style.transition = 'opacity .35s ease, transform .35s ease';
    // trigger reflow then animate
    requestAnimationFrame(() => requestAnimationFrame(() => {
      div.style.opacity = '1';
      div.style.transform = 'translateY(0)';
    }));
  });

  reportContent.classList.remove('hidden');
  reportActions.classList.remove('hidden');

  // scroll to report on mobile
  if (window.innerWidth < 900) {
    reportCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function infoItem(label, value) {
  return `<div class="info-item">
    <span class="info-label">${label}</span>
    <span class="info-value">${esc(value)}</span>
  </div>`;
}

function esc(str) {
  return String(str)
    .replace(/&/g,'&amp;')
    .replace(/</g,'&lt;')
    .replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;');
}

// ── Toast ─────────────────────────────────────────────────────
let toastTimeout = null;
function showToast(msg, type = 'info') {
  const toast = document.getElementById('toast');
  toast.textContent = msg;
  toast.className   = `toast toast-${type}`;
  if (toastTimeout) clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => { toast.className = 'toast hidden'; }, 3500);
}

// ── Spinner CSS (injected) ─────────────────────────────────────
const style = document.createElement('style');
style.textContent = `
  .spin { animation: spin .8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
`;
document.head.appendChild(style);

// ── Clinical Engine Badge ─────────────────────────────────────
function updateEngineBadge(stats) {
  const badge = document.getElementById('engineBadge');
  if (!badge) return;
  badge.innerHTML = `
    <span class="engine-badge-icon">⚖️</span>
    <span>Clinical Rule Engine &middot; <strong>${stats.classes}</strong> conditions
      &middot; <strong>100%</strong> deterministic logic
    </span>`;
  badge.classList.remove('hidden');
}

