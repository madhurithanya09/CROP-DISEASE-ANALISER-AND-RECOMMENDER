"""
================================================================
  CROP DISEASE ANALYSER & FERTILISER RECOMMENDER
  FILE 4: app.py  —  Streamlit Web App
================================================================
HOW TO RUN:
  cd C:\Python_project\procodenew
  python -m pip install streamlit
  streamlit run app.py

Then open browser at: http://localhost:8501
================================================================
"""

import os
import sys
import tempfile
import streamlit as st
from PIL import Image

# ── Add project folder to path so predict.py is importable ───
BASE_DIR = r"C:\Python_project\procodenew"
sys.path.insert(0, BASE_DIR)

# ================================================================
#  PAGE CONFIG
# ================================================================
st.set_page_config(
    page_title = "Crop Disease Analyser",
    page_icon  = "🌿",
    layout     = "wide",
    initial_sidebar_state = "collapsed",
)

# ================================================================
#  CUSTOM CSS — dark green theme
# ================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    background-color: #0b1a0b;
}

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #122112 0%, #0b180b 100%);
    border: 1px solid #1e4d1e;
    border-radius: 18px;
    padding: 36px 44px;
    text-align: center;
    margin-bottom: 28px;
}
.app-header h1 { color: #6fcf3a; font-size: 2.8rem; font-weight: 900;
                 margin: 0; letter-spacing: -1.5px; }
.app-header .sub { color: #6a9a6a; font-size: 1rem; margin-top: 6px; }
.app-header .tag { color: #3a6a3a; font-size: 0.8rem; margin-top: 4px; }

/* ── Cards ── */
.card {
    background: #122112;
    border: 1px solid #1e4a1e;
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 14px;
}
.card h3 {
    color: #6fcf3a;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 0 0 10px 0;
}
.card p, .card li {
    color: #b8dbb8;
    font-size: 0.93rem;
    line-height: 1.75;
    margin: 0;
}
.card ul { padding-left: 20px; margin: 0; }
.card li { margin-bottom: 6px; }

/* ── Disease header ── */
.disease-title {
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 14px;
}
.disease-title.healthy  { background:#0d2e0d; border-left:5px solid #43a047; }
.disease-title.warning  { background:#2a1f0a; border-left:5px solid #fb8c00; }
.disease-title.critical { background:#2a0a0a; border-left:5px solid #e53935; }

.disease-title h2 { color: #e8f5e9; font-size: 1.55rem; margin: 4px 0; }
.disease-title .dis-name { color: #a5d6a7; font-size: 1.05rem; margin: 0; }
.disease-title .sev { color: #7a9a7a; font-size: 0.85rem; margin-top: 6px; }

/* ── Badge ── */
.badge {
    display: inline-block; padding: 4px 16px;
    border-radius: 99px; font-size: 0.75rem;
    font-weight: 800; margin-bottom: 10px; letter-spacing: 0.5px;
}
.badge.healthy  { background:#1b5e20; color:#a5d6a7; }
.badge.warning  { background:#4e2a00; color:#ffcc80; }
.badge.critical { background:#7f0000; color:#ff8a80; }

/* ── Confidence bar ── */
.bar-bg {
    background: #1a3a1a; border-radius: 99px;
    height: 10px; margin: 3px 0 14px 0;
}
.bar-fill {
    background: linear-gradient(90deg, #2e7d32, #6fcf3a);
    border-radius: 99px; height: 10px;
}
.bar-label {
    display: flex; justify-content: space-between;
    color: #6a9a6a; font-size: 0.82rem; margin-bottom: 2px;
}
.bar-label span:last-child { color: #6fcf3a; font-weight: 700; }

/* ── Upload area ── */
.upload-hint { color: #3a5c3a; font-size: 0.83rem;
               text-align: center; margin-top: 6px; }
.empty-box {
    background: #122112; border: 2px dashed #1e4a1e;
    border-radius: 14px; padding: 70px 20px;
    text-align: center; color: #3a5c3a;
}
.empty-box .icon { font-size: 3rem; }
.empty-box p { margin-top: 10px; font-size: 0.95rem; }

/* ── Streamlit overrides ── */
div[data-testid="stFileUploader"] {
    background: #122112 !important;
    border: 2px dashed #1e4a1e !important;
    border-radius: 14px !important;
    padding: 16px !important;
}
.stButton > button {
    background: #2e7d32 !important;
    color: white !important; font-weight: 700 !important;
    border: none !important; border-radius: 10px !important;
    padding: 13px 28px !important; font-size: 1rem !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: #6fcf3a !important; color: #0b1a0b !important;
}
</style>
""", unsafe_allow_html=True)

# ================================================================
#  HEADER
# ================================================================
st.markdown("""
<div class="app-header">
  <h1>🌿 Crop Disease Analyser</h1>
  <p class="sub">Upload a crop leaf image — get instant disease detection,<br>
     treatment & fertiliser recommendations</p>
  <p class="tag">EfficientNet-B2 &nbsp;·&nbsp; 38 Disease Classes &nbsp;·&nbsp; PlantVillage Dataset</p>
</div>
""", unsafe_allow_html=True)

# ================================================================
#  CHECK MODEL EXISTS
# ================================================================
MODEL_DIR = os.path.join(BASE_DIR, "model_output")

USE_MOCK = False
if not os.path.exists(os.path.join(MODEL_DIR, "best_model.pth")):
    st.warning("""
     Running in DEMO MODE**
    
        `python train_model.py`
    """)
    USE_MOCK = True

# ================================================================
#  LOAD MODEL (cached — loads only once)
# ================================================================
@st.cache_resource(show_spinner=False)
def load_model_cached(use_mock=False):
    if use_mock:
        return "MOCK_MODEL", {"0": "Mock"}, "cpu"
    from predict import load_predictor
    return load_predictor(MODEL_DIR)

with st.spinner("Loading model weights..."):
    try:
        model, idx_to_class, device = load_model_cached(USE_MOCK)
        if USE_MOCK:
            st.info("Demo Mode Active — Using simulated predictions.")
        else:
            n_classes = len(idx_to_class)
            st.success(
                f"Model ready — **{n_classes} disease classes** — "
                f"Device: **{device.upper()}**"
            )
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

# ================================================================
#  LAYOUT
# ================================================================
col_left, col_right = st.columns([1, 1.6], gap="large")

with col_left:
    st.markdown("### 📤 Upload Leaf Image")
    uploaded = st.file_uploader(
        "Drag and drop or click to upload",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed",
    )
    st.markdown('<p class="upload-hint">Supported: JPG · PNG · BMP · WEBP</p>',
                unsafe_allow_html=True)

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Uploaded leaf image", use_column_width=True)
        do_analyse = st.button("🔍  Analyse Disease")
    else:
        st.markdown("""
        <div class="empty-box">
          <div class="icon">🍃</div>
          <p>Upload a leaf photo to begin analysis</p>
        </div>
        """, unsafe_allow_html=True)
        do_analyse = False

# ================================================================
#  RESULT PANEL
# ================================================================
with col_right:
    if uploaded and do_analyse:
        with st.spinner("Analysing image..."):
            try:
                if USE_MOCK:
                    import random
                    import time
                    from predict import DB
                    time.sleep(1.5) # Simulate processing time
                    
                    classes = list(DB.keys())
                    pred_class = random.choice(classes)
                    confidence = random.uniform(0.75, 0.98)
                    info = DB[pred_class]
                    
                    other_classes = random.sample([c for c in classes if c != pred_class], 4)
                    top_k_preds = [(pred_class, confidence)]
                    remaining_conf = 1.0 - confidence
                    for c in other_classes:
                        conf = random.uniform(0.01, remaining_conf * 0.5)
                        top_k_preds.append((c, conf))
                        remaining_conf -= conf
                        
                    top_k_preds.sort(key=lambda x: x[1], reverse=True)
                    
                    result = {
                        "predicted_class": pred_class,
                        "confidence": confidence,
                        "disease_info": info,
                        "top_k_preds": top_k_preds
                    }
                else:
                    from predict import predict
                    
                    # Save to temp file
                    suffix = "." + uploaded.name.split(".")[-1]
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(uploaded.getbuffer())
                        tmp_path = tmp.name

                    result     = predict(tmp_path, MODEL_DIR, top_k=5)
                    os.unlink(tmp_path)

                info       = result["disease_info"]
                pred_class = result["predicted_class"]
                confidence = result["confidence"]
                severity   = info.get("severity", "").upper()
                is_healthy  = "healthy" in pred_class.lower()
                is_critical = any(w in severity for w in ("CRITICAL", "HIGH"))

                # ── Disease header ─────────────────────────────
                if is_healthy:
                    header_cls = "healthy"
                    badge_cls  = "healthy"
                    badge_text = "HEALTHY PLANT"
                elif is_critical:
                    header_cls = "critical"
                    badge_cls  = "critical"
                    badge_text = "CRITICAL — ACT NOW"
                else:
                    header_cls = "warning"
                    badge_cls  = "warning"
                    badge_text = "DISEASE DETECTED"

                st.markdown(f"""
                <div class="disease-title {header_cls}">
                  <span class="badge {badge_cls}">{badge_text}</span>
                  <h2>{info["crop"]}</h2>
                  <p class="dis-name">{info["disease"]}</p>
                  <p class="sev">Severity &nbsp;:&nbsp; {info["severity"]}</p>
                </div>
                """, unsafe_allow_html=True)

                # ── Confidence bar ─────────────────────────────
                conf_pct = int(confidence * 100)
                st.markdown(f"""
                <div class="bar-label">
                  <span>Prediction Confidence</span>
                  <span>{conf_pct}%</span>
                </div>
                <div class="bar-bg">
                  <div class="bar-fill" style="width:{conf_pct}%"></div>
                </div>
                """, unsafe_allow_html=True)

                # ── Cause & Symptoms ───────────────────────────
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"""
                    <div class="card">
                      <h3>Cause</h3>
                      <p>{info["cause"]}</p>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    st.markdown(f"""
                    <div class="card">
                      <h3>Symptoms</h3>
                      <p>{info["symptoms"]}</p>
                    </div>
                    """, unsafe_allow_html=True)

                # ── Medication ─────────────────────────────────
                med_html = "".join(f"<li>{m}</li>" for m in info["medication"])
                st.markdown(f"""
                <div class="card">
                  <h3>💊 Medication & Treatment</h3>
                  <ul>{med_html}</ul>
                </div>
                """, unsafe_allow_html=True)

                # ── Fertiliser ─────────────────────────────────
                fert_html = "".join(f"<li>{f}</li>" for f in info["fertiliser"])
                st.markdown(f"""
                <div class="card">
                  <h3>🌱 Fertiliser Recommendation</h3>
                  <ul>{fert_html}</ul>
                </div>
                """, unsafe_allow_html=True)

                # ── Prevention ─────────────────────────────────
                st.markdown(f"""
                <div class="card">
                  <h3>🛡️ Prevention</h3>
                  <p>{info["prevention"]}</p>
                </div>
                """, unsafe_allow_html=True)

                # ── Top-5 predictions ──────────────────────────
                st.markdown("### 📊 Top-5 Predictions")
                for cls, prob in result["top_k_preds"]:
                    label = cls.replace("___", " → ").replace("_", " ")
                    pct   = prob * 100
                    st.markdown(f"""
                    <div class="bar-label">
                      <span>{label}</span>
                      <span>{pct:.1f}%</span>
                    </div>
                    <div class="bar-bg">
                      <div class="bar-fill" style="width:{pct:.1f}%"></div>
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error during analysis: {e}")

    else:
        st.markdown("""
        <div class="empty-box">
          <div class="icon">📋</div>
          <p>Results will appear here</p>
          <p style="font-size:0.85rem;margin-top:4px">
            Upload a leaf image and click Analyse
          </p>
        </div>
        """, unsafe_allow_html=True)


st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#3a5c3a; font-size:0.8rem; padding:10px">
  Crop Disease Analyser &nbsp;·&nbsp; EfficientNet-B2 &nbsp;·&nbsp;
  PlantVillage Dataset — 38 classes &nbsp;·&nbsp;
  <span style="color:#1e4a1e">For educational and research use only</span>
</div>
""", unsafe_allow_html=True)
