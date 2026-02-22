"""
app.py
------
Flask HITL interface.
  – Loan officer enters applicant attributes
  – Sees model prediction + probability bar
  – Can correct the label and save to hitl_records/hitl_corrections.csv
Run: python app.py   (from nasfilter/ directory)
"""

import os, json, pickle, datetime
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string
from scipy.special import expit

app = Flask(__name__)

# ── load artefacts ────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "reference_model.pkl")
INFO_PATH  = os.path.join(BASE_DIR, "data",   "col_info.json")
HITL_CSV   = os.path.join(BASE_DIR, "hitl_records", "hitl_corrections.csv")
os.makedirs(os.path.join(BASE_DIR, "hitl_records"), exist_ok=True)

with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)
with open(INFO_PATH, "r") as f:
    COL_INFO = json.load(f)

NUM_COLS  = COL_INFO["num_cols"]
CAT_COLS  = COL_INFO["cat_cols"]
ALL_FEATS = COL_INFO["feature_names"]
LABEL_MAPS = COL_INFO["label_maps"]          # {col: {int_val: orig_str}}
SCALER_MEAN = np.array(COL_INFO["scaler_mean"])
SCALER_STD  = np.array(COL_INFO["scaler_std"])
NUM_IDX     = COL_INFO["num_col_indices"]
CAT_IDX     = COL_INFO["cat_col_indices"]

# Reverse label map: original_str -> int code (for encoding user input)
REV_LABEL = {col: {v: int(k) for k, v in mp.items()}
             for col, mp in LABEL_MAPS.items()}

# ── HTML template ─────────────────────────────────────────────────────────────
HTML = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NasFilter — HITL Loan Risk Prediction</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:      #f5f7fa;
    --card:    #ffffff;
    --border:  #e2e8f0;
    --accent:  #2c7bb6;
    --danger:  #d7191c;
    --safe:    #1a9641;
    --muted:   #64748b;
    --text:    #1e293b;
    --radius:  10px;
    --shadow:  0 2px 12px rgba(0,0,0,.08);
  }

  body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 2rem 1rem;
  }

  .page-wrapper { max-width: 900px; margin: 0 auto; }

  /* ── header ── */
  header {
    display: flex; align-items: center; gap: 1rem;
    margin-bottom: 2rem;
    padding-bottom: 1.25rem;
    border-bottom: 2px solid var(--border);
  }
  header .badge {
    background: var(--accent); color: #fff;
    font-size: .7rem; font-weight: 700; letter-spacing: .06em;
    padding: .25rem .6rem; border-radius: 4px; text-transform: uppercase;
  }
  header h1 { font-size: 1.45rem; font-weight: 700; color: var(--text); }
  header p  { font-size: .85rem; color: var(--muted); margin-top: .15rem; }

  /* ── card ── */
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 1.75rem;
    margin-bottom: 1.5rem;
  }
  .card-title {
    font-size: .8rem; font-weight: 700; letter-spacing: .08em;
    text-transform: uppercase; color: var(--muted);
    margin-bottom: 1.2rem; padding-bottom: .5rem;
    border-bottom: 1px solid var(--border);
  }

  /* ── form grid ── */
  .form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 1rem;
  }
  .field label {
    display: block; font-size: .8rem; font-weight: 600;
    color: var(--muted); margin-bottom: .3rem;
  }
  .field input, .field select {
    width: 100%; padding: .5rem .75rem;
    border: 1px solid var(--border); border-radius: 6px;
    font-size: .9rem; color: var(--text);
    background: var(--bg);
    transition: border-color .15s;
  }
  .field input:focus, .field select:focus {
    outline: none; border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(44,123,182,.15);
  }

  /* ── predict button ── */
  .btn-predict {
    display: block; width: 100%;
    margin-top: 1.5rem;
    padding: .75rem;
    background: var(--accent); color: #fff;
    border: none; border-radius: 7px;
    font-size: 1rem; font-weight: 700; cursor: pointer;
    letter-spacing: .03em;
    transition: background .15s, transform .1s;
  }
  .btn-predict:hover { background: #1d5e96; transform: translateY(-1px); }

  /* ── result panel ── */
  #result-panel { display: none; }
  .result-badge {
    display: inline-block;
    padding: .4rem 1rem; border-radius: 20px;
    font-weight: 700; font-size: 1rem; margin-bottom: 1rem;
  }
  .result-badge.good { background: #dcfce7; color: var(--safe); }
  .result-badge.bad  { background: #fee2e2; color: var(--danger); }

  .prob-row { display: flex; align-items: center; gap: .75rem; margin: .4rem 0; }
  .prob-label { font-size: .82rem; color: var(--muted); width: 90px; flex-shrink: 0; }
  .prob-bar-wrap {
    flex: 1; height: 10px; background: var(--border);
    border-radius: 99px; overflow: hidden;
  }
  .prob-bar { height: 100%; border-radius: 99px; transition: width .4s; }
  .prob-bar.good { background: var(--safe); }
  .prob-bar.bad  { background: var(--danger); }
  .prob-val { font-size: .82rem; font-weight: 700; width: 42px; text-align: right; }

  /* ── HITL correction ── */
  .correction-row {
    display: flex; align-items: center; gap: 1rem;
    margin-top: 1.25rem; flex-wrap: wrap;
  }
  .correction-row label { font-size: .88rem; font-weight: 600; color: var(--muted); }
  .seg-btn {
    flex: 1; padding: .5rem; border: 2px solid var(--border);
    border-radius: 7px; font-size: .9rem; font-weight: 600;
    background: #fff; cursor: pointer; transition: all .15s;
  }
  .seg-btn.active-good { border-color: var(--safe);   background: #dcfce7; color: var(--safe); }
  .seg-btn.active-bad  { border-color: var(--danger); background: #fee2e2; color: var(--danger); }

  .btn-save {
    display: block; width: 100%; margin-top: 1rem;
    padding: .65rem;
    background: #fff; color: var(--accent);
    border: 2px solid var(--accent); border-radius: 7px;
    font-size: .95rem; font-weight: 700; cursor: pointer;
    transition: all .15s;
  }
  .btn-save:hover { background: var(--accent); color: #fff; }

  /* ── toast ── */
  #toast {
    position: fixed; bottom: 2rem; right: 2rem;
    padding: .7rem 1.2rem; border-radius: 8px;
    font-size: .9rem; font-weight: 600; color: #fff;
    background: var(--safe); opacity: 0;
    transition: opacity .3s; pointer-events: none;
    z-index: 999;
  }
  #toast.show { opacity: 1; }

  /* ── records table ── */
  .records-summary {
    font-size: .82rem; color: var(--muted); margin-bottom: .75rem;
  }
  table { width: 100%; border-collapse: collapse; font-size: .82rem; }
  th { text-align: left; padding: .45rem .6rem; border-bottom: 2px solid var(--border);
       color: var(--muted); font-weight: 700; font-size: .75rem;
       text-transform: uppercase; letter-spacing: .05em; }
  td { padding: .4rem .6rem; border-bottom: 1px solid var(--border); }
  tr:last-child td { border-bottom: none; }
  .tag { display: inline-block; padding: .15rem .5rem; border-radius: 4px;
         font-size: .75rem; font-weight: 700; }
  .tag-good { background: #dcfce7; color: var(--safe); }
  .tag-bad  { background: #fee2e2; color: var(--danger); }
  .tag-diff { background: #fef3c7; color: #92400e; }
</style>
</head>

<body>
<div class="page-wrapper">

  <!-- header -->
  <header>
    <div>
      <span class="badge">NasFilter HITL</span>
      <h1>Loan Credit Risk — Human-in-the-Loop Correction Interface</h1>
      <p>Enter applicant details → Review model prediction → Confirm or correct → Save</p>
    </div>
  </header>

  <!-- input form -->
  <div class="card">
    <div class="card-title">Applicant Information</div>
    <form id="predict-form">
      <div class="form-grid">

        <div class="field">
          <label>Age</label>
          <input type="number" name="Age" min="18" max="90" value="35" required>
        </div>

        <div class="field">
          <label>Sex</label>
          <select name="Sex">
            <option>male</option>
            <option>female</option>
          </select>
        </div>

        <div class="field">
          <label>Job (0–3)</label>
          <input type="number" name="Job" min="0" max="3" value="1" required>
        </div>

        <div class="field">
          <label>Housing</label>
          <select name="Housing">
            <option>own</option>
            <option>free</option>
            <option>rent</option>
          </select>
        </div>

        <div class="field">
          <label>Saving Accounts</label>
          <select name="Saving accounts">
            <option>little</option>
            <option>moderate</option>
            <option>quite rich</option>
            <option>rich</option>
          </select>
        </div>

        <div class="field">
          <label>Checking Account</label>
          <select name="Checking account">
            <option value="little">little</option>
            <option value="moderate">moderate</option>
            <option value="rich">rich</option>
          </select>
        </div>

        <div class="field">
          <label>Credit Amount (DM)</label>
          <input type="number" name="Credit amount" min="100" max="20000" value="3000" required>
        </div>

        <div class="field">
          <label>Duration (months)</label>
          <input type="number" name="Duration" min="1" max="72" value="24" required>
        </div>

        <div class="field">
          <label>Purpose</label>
          <select name="Purpose">
            <option>car</option>
            <option>furniture/equipment</option>
            <option>radio/TV</option>
            <option>domestic appliances</option>
            <option>repairs</option>
            <option>education</option>
            <option>business</option>
            <option>vacation/others</option>
          </select>
        </div>

      </div><!-- end form-grid -->
      <button type="submit" class="btn-predict">▶  Generate Prediction</button>
    </form>
  </div>

  <!-- result panel -->
  <div class="card" id="result-panel">
    <div class="card-title">Model Prediction</div>

    <div id="result-badge" class="result-badge"></div>

    <div class="prob-row">
      <span class="prob-label">Good Credit</span>
      <div class="prob-bar-wrap">
        <div id="bar-good" class="prob-bar good" style="width:0%"></div>
      </div>
      <span id="val-good" class="prob-val"></span>
    </div>
    <div class="prob-row">
      <span class="prob-label">Bad Credit</span>
      <div class="prob-bar-wrap">
        <div id="bar-bad" class="prob-bar bad" style="width:0%"></div>
      </div>
      <span id="val-bad" class="prob-val"></span>
    </div>

    <!-- HITL correction -->
    <hr style="margin:1.25rem 0; border-color:var(--border)">
    <div class="card-title">HITL Correction</div>
    <p style="font-size:.85rem;color:var(--muted);margin-bottom:.75rem">
      Confirm the model's prediction or select the correct label below.
    </p>
    <div class="correction-row">
      <label>Correct Label:</label>
      <button type="button" class="seg-btn" id="btn-good"
              onclick="selectLabel('Good')">✓  Good Credit</button>
      <button type="button" class="seg-btn" id="btn-bad"
              onclick="selectLabel('Bad')">✗  Bad Credit</button>
    </div>
    <button class="btn-save" onclick="saveCorrection()">💾  Save HITL Correction</button>
  </div>

  <!-- records table -->
  <div class="card">
    <div class="card-title">Saved HITL Correction Records</div>
    <div class="records-summary" id="rec-summary">Loading…</div>
    <div id="records-table"></div>
  </div>

</div><!-- end page-wrapper -->

<div id="toast">✓ Correction saved</div>

<script>
let currentFeatures = null;
let currentPrediction = null;
let selectedLabel = null;

// ── predict ─────────────────────────────────────────────────────────────────
document.getElementById('predict-form').addEventListener('submit', async e => {
  e.preventDefault();
  const fd   = new FormData(e.target);
  const body = Object.fromEntries(fd.entries());

  const resp = await fetch('/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  const data = await resp.json();
  if (data.error) { alert(data.error); return; }

  currentFeatures   = body;
  currentPrediction = data.prediction;
  selectedLabel     = data.prediction;   // default = model prediction

  // show panel
  document.getElementById('result-panel').style.display = 'block';

  const badge = document.getElementById('result-badge');
  badge.textContent = data.prediction === 'Good'
    ? '✓  Good Credit Risk' : '✗  Bad Credit Risk';
  badge.className = 'result-badge ' + (data.prediction === 'Good' ? 'good' : 'bad');

  const pGood = (data.prob_good * 100).toFixed(1);
  const pBad  = (data.prob_bad  * 100).toFixed(1);
  document.getElementById('bar-good').style.width = pGood + '%';
  document.getElementById('bar-bad').style.width  = pBad  + '%';
  document.getElementById('val-good').textContent = pGood + '%';
  document.getElementById('val-bad').textContent  = pBad  + '%';

  // pre-select the predicted label
  selectLabel(data.prediction);

  document.getElementById('result-panel').scrollIntoView({behavior:'smooth'});
});

// ── label selector ───────────────────────────────────────────────────────────
function selectLabel(label) {
  selectedLabel = label;
  document.getElementById('btn-good').className =
    'seg-btn' + (label === 'Good' ? ' active-good' : '');
  document.getElementById('btn-bad').className =
    'seg-btn' + (label === 'Bad'  ? ' active-bad'  : '');
}

// ── save ─────────────────────────────────────────────────────────────────────
async function saveCorrection() {
  if (!currentFeatures || !selectedLabel) {
    alert('Please generate a prediction first.'); return;
  }
  const payload = {
    features:          currentFeatures,
    model_prediction:  currentPrediction,
    hitl_correction:   selectedLabel,
  };
  const resp = await fetch('/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await resp.json();
  if (data.status === 'ok') {
    showToast('✓ Correction saved');
    loadRecords();
  } else {
    alert('Save failed: ' + data.error);
  }
}

// ── load records ──────────────────────────────────────────────────────────────
async function loadRecords() {
  const resp = await fetch('/records');
  const data = await resp.json();
  const summary = document.getElementById('rec-summary');
  const tableDiv = document.getElementById('records-table');

  if (!data.records || data.records.length === 0) {
    summary.textContent = 'No corrections saved yet.';
    tableDiv.innerHTML  = '';
    return;
  }

  summary.textContent = `${data.total} corrections saved
    | Agreed: ${data.agreed}  |  Corrected: ${data.corrected}`;

  // show last 10
  const rows = data.records.slice(-10).reverse();
  let html = `<table>
    <thead><tr>
      <th>#</th><th>Timestamp</th><th>Age</th><th>Credit</th>
      <th>Duration</th><th>Model</th><th>Correction</th><th>Changed?</th>
    </tr></thead><tbody>`;

  rows.forEach((r, i) => {
    const changed = r.model_prediction !== r.hitl_correction;
    html += `<tr>
      <td>${r.id}</td>
      <td>${r.timestamp.slice(0,19)}</td>
      <td>${r.Age}</td>
      <td>${r['Credit amount']}</td>
      <td>${r.Duration}</td>
      <td><span class="tag tag-${r.model_prediction.toLowerCase()}">${r.model_prediction}</span></td>
      <td><span class="tag tag-${r.hitl_correction.toLowerCase()}">${r.hitl_correction}</span></td>
      <td>${changed ? '<span class="tag tag-diff">Changed</span>' : '—'}</td>
    </tr>`;
  });
  html += '</tbody></table>';
  tableDiv.innerHTML = html;
}

// ── toast ──────────────────────────────────────────────────────────────────────
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2800);
}

// init
loadRecords();
</script>
</body>
</html>
"""

# ── utilities ─────────────────────────────────────────────────────────────────

def encode_input(form_data: dict) -> np.ndarray:
    """
    Convert raw form values (strings) into the scaled feature vector
    expected by the trained model.
    """
    row = {}

    # Numerics: convert and scale
    for col, idx in zip(NUM_COLS, NUM_IDX):
        raw = float(form_data.get(col, 0))
        row[col] = (raw - SCALER_MEAN[NUM_COLS.index(col)]) / \
                         SCALER_STD[NUM_COLS.index(col)]

    # Categoricals: label-encode
    for col in CAT_COLS:
        raw = str(form_data.get(col, "")).strip().lower()
        # match case-insensitively
        code = None
        for k, v in REV_LABEL[col].items():
            if k.lower() == raw:
                code = v; break
        if code is None:
            code = 0   # fallback
        row[col] = code

    # Assemble in feature order
    x = np.array([row[f] for f in ALL_FEATS], dtype=float)
    return x.reshape(1, -1)


# ── routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        x    = encode_input(data)
        prob = MODEL.predict_proba(x)[0]          # [p_bad, p_good]
        pred = "Good" if prob[1] >= 0.5 else "Bad"
        return jsonify({
            "prediction": pred,
            "prob_good":  round(float(prob[1]), 4),
            "prob_bad":   round(float(prob[0]), 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/save", methods=["POST"])
def save():
    try:
        payload = request.get_json(force=True)
        feat    = payload["features"]
        rec = {
            "timestamp":       datetime.datetime.utcnow().isoformat(),
            "model_prediction":payload["model_prediction"],
            "hitl_correction": payload["hitl_correction"],
        }
        for k, v in feat.items():
            rec[k] = v

        # Append to CSV
        df_new = pd.DataFrame([rec])
        if os.path.exists(HITL_CSV):
            df_new.to_csv(HITL_CSV, mode="a", header=False, index=False)
        else:
            df_new.to_csv(HITL_CSV, mode="w", header=True,  index=False)

        return jsonify({"status": "ok"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/records")
def records():
    try:
        if not os.path.exists(HITL_CSV):
            return jsonify({"records": [], "total": 0,
                            "agreed": 0, "corrected": 0})
        df = pd.read_csv(HITL_CSV)
        df.insert(0, "id", range(1, len(df)+1))
        agreed    = int((df["model_prediction"] == df["hitl_correction"]).sum())
        corrected = int((df["model_prediction"] != df["hitl_correction"]).sum())
        return jsonify({
            "records":   df.to_dict(orient="records"),
            "total":     len(df),
            "agreed":    agreed,
            "corrected": corrected,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("="*55)
    print("  NasFilter HITL Interface")
    print("  http://127.0.0.1:5000")
    print("="*55)
    app.run(debug=False, port=5000)
