import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="RockPredict | Geomechanical Surrogate Model",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    border: 1px solid rgba(255,255,255,0.08);
}

.main-header h1 {
    color: #ffffff;
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}

.main-header p {
    color: #a0aec0;
    font-size: 1rem;
    margin-top: 0.5rem;
}

.prediction-card {
    background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
    border-radius: 14px;
    padding: 1.8rem;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.06);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    min-height: 160px;
}

.prediction-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.4);
}

.pred-label {
    color: #718096;
    font-size: 0.85rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.5rem;
}

.pred-value {
    font-size: 2.8rem;
    font-weight: 700;
    margin: 0.3rem 0;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.pred-unit {
    color: #a0aec0;
    font-size: 0.9rem;
    font-weight: 400;
}

.accuracy-bar-container {
    background: #1a1a2e;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.8rem;
    border: 1px solid rgba(255,255,255,0.05);
}

.accuracy-label {
    color: #e2e8f0;
    font-weight: 600;
    font-size: 0.95rem;
}

.accuracy-value {
    font-weight: 700;
    font-size: 1.1rem;
}

.acc-green  { color: #48bb78; }
.acc-yellow { color: #ecc94b; }
.acc-red    { color: #fc8181; }

.version-badge {
    display: inline-block;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.sidebar-info {
    background: rgba(102, 126, 234, 0.1);
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 10px;
    padding: 1rem;
    color: #a0aec0;
    font-size: 0.85rem;
    line-height: 1.5;
}

.footer-text {
    text-align: center;
    color: #4a5568;
    font-size: 0.8rem;
    margin-top: 3rem;
    padding: 1rem;
    border-top: 1px solid rgba(255,255,255,0.05);
}
</style>
""", unsafe_allow_html=True)

# =============================================================================
# MODEL LOADING
# =============================================================================

FEAT_NAMES = [
    'S', 'L', 'phi', 'Ui', 'Ti',
    'TanFric', 'BlockProxy',
    'P', 'RB', 'RB2', 'SlRatio', 'LogSlRatio',
    'UixRB', 'InvUixP', 'SoUi', 'FricP', 'Brittleness'
]

@st.cache_resource
def load_models():
    """Load trained Hybrid Ensemble models and accuracy metadata."""
    model_path = os.path.join("models", "final_models_v9.pkl")
    meta_path  = os.path.join("models", "model_metadata_v9.json")

    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        return None, None

    with open(model_path, 'rb') as f:
        models = pickle.load(f)
    with open(meta_path, 'r') as f:
        metadata = json.load(f)

    return models, metadata


def predict(S, L, phi, Ui, Ti, models_dict):
    """Build V9 features and predict all 4 targets."""
    eps = 1e-9
    P  = L / (L + S + eps)
    RB = S / (L + S + eps)

    X_np = np.array([[
        S, L, phi, Ui, Ti,
        np.tan(np.radians(phi)),
        S**2 / (L + eps),
        P, RB, RB**2,
        S / (L + eps),
        np.log(max(S / (L + eps), 1e-9)),
        Ui * RB,
        (1.0 / (Ui + eps)) * P,
        S / (Ui + eps),
        phi * P,
        Ui / (Ti + eps)
    ]])

    X_df = pd.DataFrame(X_np, columns=FEAT_NAMES)

    predictions = {}
    for tgt, bundle in models_dict.items():
        pred = bundle['model'].predict(X_df)[0]
        if bundle.get('use_log', False):
            pred = np.expm1(pred)
        predictions[tgt] = round(float(pred), 2)

    return predictions


# =============================================================================
# SIDEBAR — INPUT PARAMETERS
# =============================================================================

st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.title("⚙️ Input Parameters")
st.sidebar.markdown("Enter the joint geometry and rock properties below.")
st.sidebar.markdown("---")

spacing_S = st.sidebar.number_input(
    "Joint Spacing (S) [m]",
    min_value=0.01, value=1.60, step=0.10, format="%.2f"
)
avg_length_L = st.sidebar.number_input(
    "Avg. Joint Length (L) [m]",
    min_value=0.01, value=5.00, step=0.10, format="%.2f"
)
friction_phi = st.sidebar.number_input(
    "Friction Angle (φ) [deg]",
    min_value=0.0, max_value=90.0, value=40.0, step=1.0, format="%.1f"
)
st.sidebar.markdown("---")
intact_ucs = st.sidebar.number_input(
    "Intact Rock UCS (MPa)",
    min_value=0.1, value=150.0, step=10.0, format="%.1f"
)
intact_tensile = st.sidebar.number_input(
    "Intact Tensile Strength (MPa)",
    min_value=0.1, value=10.0, step=1.0, format="%.1f"
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div class="sidebar-info">
    <strong>How it works:</strong><br>
    This surrogate model replaces expensive PFC2D simulations with instant ML predictions.
    Enter your Discrete Fracture Network (DFN) parameters and get predicted rock mass
    properties in milliseconds.
</div>
""", unsafe_allow_html=True)

# =============================================================================
# MAIN BODY
# =============================================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>⛏️ RockPredict — Geomechanical Surrogate Model</h1>
    <p>Instantly predict rock mass strength and stiffness from joint network parameters.
    <span class="version-badge">V9 — CatBoost/XGBoost Hybrid Ensemble</span></p>
</div>
""", unsafe_allow_html=True)

# Load models
models_dict, metadata = load_models()

if models_dict is None:
    st.error(
        "**Model files not found.** Please ensure `final_models_v9.pkl` and "
        "`model_metadata_v9.json` are placed inside the `models/` directory."
    )
    st.stop()

# Run prediction
preds = predict(spacing_S, avg_length_L, friction_phi, intact_ucs, intact_tensile, models_dict)

# ---- Prediction Cards ----
st.markdown("### 🔬 Predicted Rock Mass Properties")

col1, col2, col3, col4 = st.columns(4)

targets_display = [
    ("UCSm (MPa)", "UCS", "MPa"),
    ("Em (GPa)",   "Young's Modulus", "GPa"),
    ("C (MPa)",    "Cohesion", "MPa"),
    ("Phi (deg.)", "Friction Angle", "°"),
]

for col, (key, label, unit) in zip([col1, col2, col3, col4], targets_display):
    val = preds[key]
    with col:
        st.markdown(f"""
        <div class="prediction-card">
            <div class="pred-label">{label}</div>
            <div class="pred-value">{val:.2f}</div>
            <div class="pred-unit">{unit}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---- Reliability Section ----
st.markdown("### 📊 Model Reliability & Accuracy")
st.markdown(
    "These are the rigorous **5-Fold Cross-Validation R² scores** on the training dataset. "
    "Use these to assess how much to trust each prediction for mine design."
)

col_left, col_right = st.columns(2)

for i, (key, label, unit) in enumerate(targets_display):
    r2 = metadata[key]['r2_cv']
    pct = r2 * 100

    if pct >= 75:
        color_class = "acc-green"
        bar_color = "#48bb78"
    elif pct >= 50:
        color_class = "acc-yellow"
        bar_color = "#ecc94b"
    else:
        color_class = "acc-red"
        bar_color = "#fc8181"

    col = col_left if i % 2 == 0 else col_right

    with col:
        st.markdown(f"""
        <div class="accuracy-bar-container">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="accuracy-label">{label} ({key})</span>
                <span class="accuracy-value {color_class}">{pct:.1f}%</span>
            </div>
            <div style="background: #2d3748; border-radius: 6px; height: 8px; margin-top: 0.6rem; overflow: hidden;">
                <div style="background: {bar_color}; width: {min(pct, 100):.0f}%; height: 100%; border-radius: 6px;
                            transition: width 0.5s ease;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---- Engineering Warnings ----
persistence = avg_length_L / (avg_length_L + spacing_S)

if spacing_S <= 0.5 and avg_length_L >= 5.0:
    st.error(
        "⚠️ **Chaotic Regime Detected:** You have entered extremely dense, long joints "
        "(High Persistence / Small Spacing). In this regime, block interlocking is severe "
        "and failure paths are highly unpredictable. Apply a higher Factor of Safety."
    )

if metadata['Em (GPa)']['r2_cv'] < 0.60:
    st.warning(
        f"**Stiffness Advisory:** Young's Modulus (Em) accuracy is "
        f"**{metadata['Em (GPa)']['r2_cv']*100:.1f}%**. This is a physical limitation "
        f"caused by the stochastic nature of joint geometry generation in PFC2D simulations "
        f"(Aleatoric Uncertainty). Apply a higher Factor of Safety for displacement calculations."
    )

# ---- Footer ----
st.markdown("""
<div class="footer-text">
    Built with CatBoost/XGBoost + Physics-Informed Feature Engineering on 532 PFC2D Simulations.<br>
    To update the model, replace the files in the <code>models/</code> folder and redeploy.
</div>
""", unsafe_allow_html=True)
