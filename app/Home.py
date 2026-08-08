# app/Home.py
import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from styles import get_global_css
st.markdown(get_global_css(), unsafe_allow_html=True)

# ── PAGE CONFIG ───────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Powered Telecom Customer Churn Prediction and Retention Intelligence System",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── GLOBAL CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

/* BASE */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* BACKGROUND */
.stApp {
    background: radial-gradient(circle at top left, #0B0F1A, #121826);
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] * {
    color: #E5E7EB !important;
}

/* TEXT */
h1, h2, h3 {
    color: #FFFFFF !important;
}
p {
    color: #A1A1AA !important;
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(90deg, #4F9CF9, #22D3EE);
    border: none;
    color: white;
    border-radius: 12px;
    padding: 10px 20px;
    transition: 0.2s;
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 12px rgba(79,156,249,0.5);
}

/* CLEAN */
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* ───────── GLASS CARD ───────── */
.glass-card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(12px);
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.12);
    padding: 1.5rem;
    text-align: center;
    height: 170px;
    transition: all 0.25s ease;
    cursor: pointer;
}

/* HOVER */
.glass-card:hover {
    transform: translateY(-6px) scale(1.02);
    border: 1px solid rgba(79,156,249,0.6);
    box-shadow:
        0 10px 30px rgba(0,0,0,0.4),
        0 0 20px rgba(79,156,249,0.25),
        0 0 40px rgba(34,211,238,0.15);
}

/* CLICK FEEDBACK */
.glass-card:active {
    transform: scale(0.98);
}

/* ICON POP */
.glass-card:hover div:first-child {
    transform: scale(1.2);
}

/* CARD TEXT */
.glass-card h3 {
    margin-top: 0.5rem;
    font-weight: 600;
}
.glass-card p {
    font-size: 0.85rem;
}

/* HERO */
.hero-title {
    font-size: 44px;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(90deg, #4F9CF9, #22D3EE);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;

    text-shadow:
        0 0 12px rgba(79,156,249,0.7),
        0 0 25px rgba(34,211,238,0.4);
}

/* SMOOTH UI */
* {
    transition: all 0.15s ease-in-out;
}
</style>
""", unsafe_allow_html=True)

# ── HERO SECTION ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 3rem 2rem;">
<div style="font-size: 3rem;">📡</div>

<h1 class="hero-title">
AI-Powered Telecom Customer Churn Prediction and Retention Intelligence System
</h1>

<p style="
margin-top: 1rem;
max-width:600px;
margin-left:auto;
margin-right:auto;
">
Predict, explain, and prevent telecom churn using AI-powered intelligence
</p>
</div>
""", unsafe_allow_html=True)

# ── NAVIGATION CARDS ─────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
<div class="glass-card">
<div style="font-size: 2rem;">📊</div>
<h3>Analytics Dashboard</h3>
<p>Churn trends & insights</p>
</div>
""", unsafe_allow_html=True)

with c2:
    st.markdown("""
<div class="glass-card">
<div style="font-size: 2rem;">🔍</div>
<h3>Predict Customer</h3>
<p>AI + SHAP analysis</p>
</div>
""", unsafe_allow_html=True)

with c3:
    st.markdown("""
<div class="glass-card">
<div style="font-size: 2rem;">👥</div>
<h3>Segmentation</h3>
<p>Customer groups & behavior</p>
</div>
""", unsafe_allow_html=True)

with c4:
    st.markdown("""
<div class="glass-card">
<div style="font-size: 2rem;">📋</div>
<h3>Churn Playbook</h3>
<p>Retention strategies</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

st.info("👈 Use the sidebar to navigate between pages")

st.markdown("---")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**🤖 Model**  \nXGBoost · SMOTE · SHAP")
with col2:
    st.markdown("**📦 Stack**  \nPython · FastAPI · Streamlit · Plotly")
with col3:
    st.markdown("**📊 Dataset**  \nIBM Telco · 7K customers")