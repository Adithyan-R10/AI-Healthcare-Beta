'use strict';

// Automatically adapt API_BASE to current origin when served on port 8000 (FastAPI),
// or default to local FastAPI dev server (port 8000) when served via Live Server (port 5500).
const API_BASE = window.location.origin.includes('8000') ? window.location.origin : 'http://127.0.0.1:8000';

const FEATURE_GROUPS = [
  { title: 'Mean measurements', suffix: 'mean' },
  { title: 'Standard error measurements', suffix: 'se' },
  { title: 'Worst measurements', suffix: 'worst' }
];
const MEASUREMENTS = ['radius', 'texture', 'perimeter', 'area', 'smoothness', 'compactness', 'concavity', 'concave points', 'symmetry', 'fractal dimension'];
// scikit-learn Wisconsin Diagnostic Breast Cancer feature order: all means, all SE, all worst.
const FEATURE_NAMES = FEATURE_GROUPS.flatMap(group => MEASUREMENTS.map(m => `${m} ${group.suffix}`));

// Typical Wisconsin Diagnostic clinical samples for testing
const SAMPLE_BENIGN = [
  13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766,
  0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 0.02387, 0.01315, 0.0198, 0.0023,
  15.11, 19.26, 99.7, 711.2, 0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259
];
const SAMPLE_MALIGNANT = [
  17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.0787,
  1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
  25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189
];

const $ = id => document.getElementById(id);
function toast(message) {
  const el = $('toast');
  el.textContent = message;
  el.classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove('show'), 4800);
}

function navigate(view) {
  document.querySelectorAll('.view').forEach(el => el.classList.toggle('active', el.id === `view-${view}`));
  document.querySelectorAll('.nav-link').forEach(el => el.classList.toggle('active', el.dataset.view === view));
  $('page-title').textContent = ({
    overview: 'Project Overview',
    ann: 'Tabular Analysis',
    cnn: 'Image Analysis',
    research: 'ResearchMind AI',
    about: 'About the Project'
  })[view] || 'Project Overview';
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
document.querySelectorAll('[data-view], [data-go]').forEach(el => {
  el.addEventListener('click', () => navigate(el.dataset.view || el.dataset.go));
});

function renderFields() {
  const container = $('feature-fields');
  container.replaceChildren();
  FEATURE_GROUPS.forEach((group, gi) => {
    const section = document.createElement('section');
    section.className = 'feature-group';
    const heading = document.createElement('h4');
    heading.textContent = group.title;
    section.appendChild(heading);
    const grid = document.createElement('div');
    grid.className = 'feature-grid';
    MEASUREMENTS.forEach((measurement, mi) => {
      const idx = gi * MEASUREMENTS.length + mi;
      const wrap = document.createElement('div');
      wrap.className = 'field';
      const label = document.createElement('label');
      label.htmlFor = `feature-${idx}`;
      label.textContent = FEATURE_NAMES[idx];
      const input = document.createElement('input');
      input.id = `feature-${idx}`;
      input.name = FEATURE_NAMES[idx];
      input.type = 'number';
      input.step = 'any';
      input.required = true;
      input.placeholder = 'Enter value';
      wrap.append(label, input);
      grid.appendChild(wrap);
    });
    section.appendChild(grid);
    container.appendChild(section);
  });
}
renderFields();

function fillSampleData(sampleArray, labelName) {
  sampleArray.forEach((val, i) => {
    const inp = $(`feature-${i}`);
    if (inp) inp.value = val;
  });
  toast(`Loaded sample ${labelName} patient features.`);
}
if ($('sample-benign')) $('sample-benign').addEventListener('click', () => fillSampleData(SAMPLE_BENIGN, 'Benign'));
if ($('sample-malignant')) $('sample-malignant').addEventListener('click', () => fillSampleData(SAMPLE_MALIGNANT, 'Malignant'));

async function fetchJSON(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    throw new Error(`Cannot connect to backend at ${API_BASE}. Ensure the FastAPI server is running.`);
  }
  if (!response.ok) {
    let detail = `Backend returned HTTP ${response.status}`;
    try {
      const body = await response.json();
      detail = typeof body.detail === 'string' ? body.detail : detail;
    } catch { }
    throw new Error(detail);
  }
  return response.json();
}

async function checkBackend() {
  try {
    const data = await fetchJSON(`${API_BASE}/health`);
    $('backend-status').textContent = 'Backend connected';
    $('backend-dot').classList.add('online');
  } catch {
    $('backend-status').textContent = 'Backend offline';
    $('backend-dot').classList.remove('online');
  }
}
checkBackend();

function validatePrediction(data) {
  if (!data || typeof data.prediction !== 'string' || !['Benign', 'Malignant'].includes(data.prediction)) {
    throw new Error('Unexpected prediction response: expected prediction = "Benign" or "Malignant".');
  }
  if (typeof data.confidence !== 'number' || !Number.isFinite(data.confidence) || data.confidence < 0 || data.confidence > 1) {
    throw new Error('Unexpected confidence response: expected a numeric confidence between 0 and 1.');
  }
}

function showPrediction(prefix, data) {
  validatePrediction(data);
  $(`${prefix}-empty`).classList.add('hidden');
  $(`${prefix}-result`).classList.remove('hidden');
  $(`${prefix}-class`).textContent = data.prediction;
  $(`${prefix}-class`).style.color = data.prediction === 'Malignant' ? '#b91c1c' : '#0f766e';
  $(`${prefix}-confidence`).textContent = `${(data.confidence * 100).toFixed(1)}%`;
  $(`${prefix}-progress`).style.width = `${Math.min(100, data.confidence * 100)}%`;

  const pBenign = Number.isFinite(data.probability_of_benign) ? (data.probability_of_benign * 100).toFixed(1) : '—';
  const pMalignant = Number.isFinite(data.probability_of_malignant) ? (data.probability_of_malignant * 100).toFixed(1) : '—';
  if ($(`${prefix}-prob-benign`)) $(`${prefix}-prob-benign`).textContent = `P(Benign): ${pBenign}%`;
  if ($(`${prefix}-prob-malignant`)) $(`${prefix}-prob-malignant`).textContent = `P(Malignant): ${pMalignant}%`;

  $(`${prefix}-result-note`).textContent =
    'Research prototype prediction only; not for clinical diagnosis. Raw probabilities are uncalibrated unless clinically validated.';
}

function renderContributions(id, values) {
  const container = $(id);
  container.replaceChildren();
  if (!Array.isArray(values) || values.length === 0) {
    container.textContent = 'Explanation not available.';
    return;
  }
  values.slice(0, 10).forEach(item => {
    if (!item || typeof item.feature !== 'string') return;
    const val = Number(item.value ?? item.contribution);
    if (!Number.isFinite(val)) return;

    const row = document.createElement('div');
    row.className = 'explain-row';
    const feature = document.createElement('span');
    feature.textContent = item.feature;
    const value = document.createElement('strong');
    value.textContent = (val > 0 ? '+' : '') + val.toFixed(4);
    value.style.color = val > 0 ? '#0f766e' : '#b91c1c';

    const bar = document.createElement('div');
    bar.className = 'explain-bar';
    const fill = document.createElement('span');
    fill.style.width = `${Math.min(100, Math.abs(val) * 100)}%`;
    fill.style.background = val > 0 ? '#14b8a6' : '#ef4444';

    bar.appendChild(fill);
    row.append(feature, value, bar);
    container.appendChild(row);
  });
}

// State for PDF Report Generation
let lastTabularPrediction = null;
let lastTabularFeatures = null;

$('ann-form').addEventListener('submit', async event => {
  event.preventDefault();
  const features = FEATURE_NAMES.map((_, i) => Number($(`feature-${i}`).value));
  if (features.some(n => !Number.isFinite(n))) {
    return toast('Please enter valid numeric values in all 30 fields.');
  }
  const button = $('ann-submit');
  button.disabled = true;
  button.textContent = 'Analyzing…';
  try {
    const data = await fetchJSON(`${API_BASE}/predict/tabular`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features })
    });
    lastTabularPrediction = data;
    lastTabularFeatures = features;

    showPrediction('ann', data);
    renderContributions('shap-content', data.shap || data.shap_explanation);
    renderContributions('lime-content', data.lime || data.lime_explanation);

    const rules = $('tree-content');
    rules.replaceChildren();
    const rulesList = data.rules || data.decision_tree_rule;
    if (Array.isArray(rulesList) && rulesList.length) {
      const list = document.createElement('ol');
      rulesList.forEach(rule => {
        const li = document.createElement('li');
        li.textContent = String(rule);
        li.style.marginBottom = '6px';
        list.appendChild(li);
      });
      rules.appendChild(list);
    } else {
      rules.textContent = 'Decision-tree rules not returned by backend.';
    }
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = 'Run ANN Prediction →';
  }
});

$('ann-form').addEventListener('reset', () => {
  $('ann-result').classList.add('hidden');
  $('ann-empty').classList.remove('hidden');
  lastTabularPrediction = null;
  lastTabularFeatures = null;
  ['shap-content', 'lime-content', 'tree-content'].forEach(id => {
    $(id).textContent = 'Available after a prediction.';
  });
});

// Tabular PDF Report Download
if ($('ann-pdf-btn')) {
  $('ann-pdf-btn').addEventListener('click', async () => {
    if (!lastTabularPrediction || !lastTabularFeatures) return toast('Run a tabular prediction first.');
    const btn = $('ann-pdf-btn');
    btn.disabled = true;
    btn.textContent = 'Generating PDF…';
    try {
      const payload = {
        prediction: lastTabularPrediction.prediction,
        confidence: lastTabularPrediction.confidence,
        probability_of_benign: lastTabularPrediction.probability_of_benign,
        probability_of_malignant: lastTabularPrediction.probability_of_malignant,
        features: lastTabularFeatures,
        shap_explanation: lastTabularPrediction.shap || lastTabularPrediction.shap_explanation || [],
        lime_explanation: lastTabularPrediction.lime || lastTabularPrediction.lime_explanation || [],
        rules: lastTabularPrediction.rules || lastTabularPrediction.decision_tree_rule || [],
      };
      const response = await fetch(`${API_BASE}/report/tabular`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!response.ok) {
        let detail = 'Failed to generate report from backend.';
        try {
          const errBody = await response.json();
          if (typeof errBody.detail === 'string') detail = errBody.detail;
        } catch { }
        throw new Error(detail);
      }
      const blob = await response.blob();
      const downloadUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = downloadUrl;
      a.download = `OncoExplain_Tabular_Report_${Date.now()}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(downloadUrl);
      toast('Tabular PDF report downloaded successfully.');
    } catch (err) {
      toast(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = '📄 Download Research Report (PDF)';
    }
  });
}

// CNN Image Prediction Workflow
let selectedImage = null;
let lastImagePrediction = null;

function selectImage(file) {
  if (!file) return;
  if (!['image/jpeg', 'image/png', 'image/bmp', 'image/tiff'].includes(file.type) && !file.name.match(/\.(png|jpe?g|bmp|tiff?)$/i)) {
    return toast('Please select a PNG, JPG, BMP, or TIFF image.');
  }
  if (file.size > 10 * 1024 * 1024) return toast('Image exceeds the 10 MB limit.');

  selectedImage = file;
  lastImagePrediction = null;
  $('filename').textContent = file.name;
  $('preview-wrap').classList.remove('hidden');

  if ($('image-preview').dataset.objectUrl) URL.revokeObjectURL($('image-preview').dataset.objectUrl);
  const url = URL.createObjectURL(file);
  $('image-preview').src = url;
  $('image-preview').dataset.objectUrl = url;

  $('cnn-submit').disabled = false;
  $('cnn-result').classList.add('hidden');
  $('cnn-empty').classList.remove('hidden');
  $('gradcam-image').classList.add('hidden');
  $('gradcam-empty').classList.remove('hidden');
  if ($('gradcam-status-badge')) $('gradcam-status-badge').classList.add('hidden');
  if ($('gradcam-status-note')) $('gradcam-status-note').classList.add('hidden');
}

$('image-input').addEventListener('change', e => selectImage(e.target.files[0]));
const dropzone = $('dropzone');
['dragenter', 'dragover'].forEach(name => dropzone.addEventListener(name, e => {
  e.preventDefault();
  dropzone.classList.add('drag');
}));
['dragleave', 'drop'].forEach(name => dropzone.addEventListener(name, e => {
  e.preventDefault();
  dropzone.classList.remove('drag');
}));
dropzone.addEventListener('drop', e => selectImage(e.dataTransfer.files[0]));

$('cnn-submit').addEventListener('click', async () => {
  if (!selectedImage) return;
  const button = $('cnn-submit');
  button.disabled = true;
  button.textContent = 'Analyzing Specimen…';
  try {
    const form = new FormData();
    form.append('file', selectedImage);

    const data = await fetchJSON(`${API_BASE}/predict/image`, {
      method: 'POST',
      body: form
    });
    lastImagePrediction = data;
    showPrediction('cnn', data);

    const badge = $('gradcam-status-badge');
    const note = $('gradcam-status-note');

    if (data.gradcam_available && typeof data.gradcam_image === 'string' && data.gradcam_image.startsWith('data:image/')) {
      $('gradcam-image').src = data.gradcam_image;
      $('gradcam-image').classList.remove('hidden');
      $('gradcam-empty').classList.add('hidden');

      if (badge) {
        badge.textContent = `Grad-CAM Active (Layer: ${data.gradcam_target_layer || 'backbone[-1]'})`;
        badge.className = 'cam-badge success';
        badge.classList.remove('hidden');
      }
      if (note) {
        note.textContent = data.gradcam_status || 'Heatmap highlights receptive fields contributing to this classification.';
        note.classList.remove('hidden');
      }
    } else {
      $('gradcam-image').classList.add('hidden');
      $('gradcam-empty').classList.remove('hidden');
      $('gradcam-empty').querySelector('p').textContent =
        data.gradcam_status || 'Grad-CAM explanation could not be generated for this image.';

      if (badge) {
        badge.textContent = 'Grad-CAM Unavailable';
        badge.className = 'cam-badge warning';
        badge.classList.remove('hidden');
      }
      if (note) {
        note.textContent = data.gradcam_status || 'Grad-CAM explanation could not be generated for this image.';
        note.classList.remove('hidden');
      }
    }
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = 'Analyze Image →';
  }
});

// Image PDF Report Download
if ($('cnn-pdf-btn')) {
  $('cnn-pdf-btn').addEventListener('click', async () => {
    if (!selectedImage) return toast('Please select and analyze an image first.');
    const btn = $('cnn-pdf-btn');
    btn.disabled = true;
    btn.textContent = 'Generating Image Report PDF…';
    try {
      const form = new FormData();
      form.append('file', selectedImage);

      const response = await fetch(`${API_BASE}/report/image`, {
        method: 'POST',
        body: form
      });
      if (!response.ok) {
        let detail = 'Failed to generate image report from backend.';
        try {
          const errBody = await response.json();
          if (typeof errBody.detail === 'string') detail = errBody.detail;
        } catch { }
        throw new Error(detail);
      }
      const blob = await response.blob();
      const downloadUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = downloadUrl;
      a.download = `OncoExplain_Image_Report_${Date.now()}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(downloadUrl);
      toast('Image analysis PDF report downloaded successfully.');
    } catch (err) {
      toast(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = '📄 Download Image Analysis Report (PDF)';
    }
  });
}

// ResearchMind AI Chat Workflow
let isResearchLoading = false;

function appendInlineFormatting(target, text) {
  const parts = String(text).split(/(\*\*[^*]+\*\*)/g);
  parts.forEach(part => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      const strong = document.createElement('strong');
      strong.textContent = part.slice(2, -2);
      target.appendChild(strong);
    } else if (part) {
      target.appendChild(document.createTextNode(part));
    }
  });
}

function renderFormattedAnswer(container, answerText) {
  const lines = String(answerText || '').split(/\r?\n/);
  let listEl = null;

  const flushList = () => {
    if (listEl) {
      container.appendChild(listEl);
      listEl = null;
    }
  };

  lines.forEach(rawLine => {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      return;
    }
    if (line === '---' || line === '***') {
      flushList();
      return;
    }
    const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
    if (headingMatch) {
      flushList();
      const h = document.createElement('h4');
      appendInlineFormatting(h, headingMatch[1]);
      container.appendChild(h);
      return;
    }
    const bulletMatch = line.match(/^(?:[-*]|\d+\.)\s+(.+)$/);
    if (bulletMatch) {
      if (!listEl) listEl = document.createElement('ul');
      const li = document.createElement('li');
      appendInlineFormatting(li, bulletMatch[1]);
      listEl.appendChild(li);
      return;
    }
    flushList();
    const p = document.createElement('p');
    appendInlineFormatting(p, line);
    container.appendChild(p);
  });

  flushList();
  if (!container.hasChildNodes()) {
    const p = document.createElement('p');
    p.textContent = String(answerText || '');
    container.appendChild(p);
  }
}

function appendResearchMessage(role, content, sources) {
  const history = $('research-messages');
  if (!history) return;

  const row = document.createElement('div');
  row.className = `chat-msg ${role}`;

  const bubble = document.createElement('div');
  bubble.className = 'chat-bubble';

  const roleEl = document.createElement('div');
  roleEl.className = 'chat-role';
  roleEl.textContent = role === 'user' ? 'You' : 'ResearchMind AI';
  bubble.appendChild(roleEl);

  if (role === 'user') {
    const p = document.createElement('p');
    p.className = 'chat-text';
    p.textContent = content;
    bubble.appendChild(p);
  } else {
    const body = document.createElement('div');
    body.className = 'chat-body';
    renderFormattedAnswer(body, content);
    bubble.appendChild(body);

    if (Array.isArray(sources) && sources.length > 0) {
      const srcWrap = document.createElement('div');
      srcWrap.className = 'chat-sources';

      const srcTitle = document.createElement('div');
      srcTitle.className = 'chat-sources-title';
      srcTitle.textContent = 'Sources';
      srcWrap.appendChild(srcTitle);

      const list = document.createElement('ul');
      list.className = 'chat-sources-list';

      sources.forEach(src => {
        const li = document.createElement('li');
        li.className = 'chat-source-item';

        const cit = document.createElement('span');
        cit.className = 'chat-citation';
        cit.textContent = src.citation || '';

        const file = document.createElement('span');
        file.className = 'chat-source-file';
        file.textContent = src.filename || 'Unknown source';

        const page = document.createElement('span');
        page.className = 'chat-source-page';
        page.textContent = src.page_number !== null && src.page_number !== undefined
          ? `Page ${src.page_number}`
          : 'Page N/A';

        li.append(cit, file, page);
        list.appendChild(li);
      });

      srcWrap.appendChild(list);
      bubble.appendChild(srcWrap);
    }
  }

  row.appendChild(bubble);
  history.appendChild(row);
  history.scrollTop = history.scrollHeight;
}

function setResearchLoading(loading) {
  isResearchLoading = loading;
  if ($('research-loading')) $('research-loading').classList.toggle('hidden', !loading);
  if ($('research-send')) {
    $('research-send').disabled = loading;
    $('research-send').textContent = loading ? 'Thinking…' : 'Send →';
  }
  if ($('research-input')) $('research-input').disabled = loading;
  document.querySelectorAll('.research-suggestion').forEach(btn => {
    btn.disabled = loading;
  });
}

function showResearchError(message) {
  const errEl = $('research-error');
  if (errEl) {
    errEl.textContent = message;
    errEl.classList.remove('hidden');
  }
  toast(message);
}

function clearResearchError() {
  const errEl = $('research-error');
  if (errEl) {
    errEl.textContent = '';
    errEl.classList.add('hidden');
  }
}

async function submitResearchQuestion(rawQuestion) {
  if (isResearchLoading) return;
  const question = String(rawQuestion || '').trim();
  if (!question) {
    showResearchError('Please enter a research question before sending.');
    return;
  }

  clearResearchError();
  appendResearchMessage('user', question);
  if ($('research-input')) $('research-input').value = '';
  setResearchLoading(true);

  try {
    const data = await fetchJSON(`${API_BASE}/research/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question })
    });

    if (!data || typeof data.answer !== 'string') {
      throw new Error('Unexpected response format from ResearchMind backend.');
    }

    appendResearchMessage('assistant', data.answer, data.sources || []);
  } catch (err) {
    showResearchError(err.message || 'Failed to retrieve a research answer.');
  } finally {
    setResearchLoading(false);
    if ($('research-input')) $('research-input').focus();
  }
}

if ($('research-form')) {
  $('research-form').addEventListener('submit', event => {
    event.preventDefault();
    submitResearchQuestion($('research-input') ? $('research-input').value : '');
  });
}

if ($('research-input')) {
  $('research-input').addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      submitResearchQuestion($('research-input').value);
    }
  });
}

document.querySelectorAll('.research-suggestion').forEach(btn => {
  btn.addEventListener('click', () => {
    submitResearchQuestion(btn.dataset.question || btn.textContent);
  });
});
