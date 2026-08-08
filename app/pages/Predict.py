import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

import joblib
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.playbook import save_prediction

st.set_page_config(page_title="Predict Churn", page_icon="🔍", layout="wide")

# ─────────────────────────────────────────
# 🌙 GLOBAL DARK UI FIX
# ─────────────────────────────────────────
st.markdown("""
<style>

/* ===== BACKGROUND ===== */
.stApp {
    background: linear-gradient(135deg, #0B0F1A, #121826);
}

/* ===== GLOBAL TEXT ===== */
html, body, p, span, div {
    color: #E5E7EB !important;
}

h1, h2, h3 {
    color: #FFFFFF !important;
}

/* ===== SIDEBAR FIX ===== */
section[data-testid="stSidebar"] {
    background: #0B0F1A !important;
}

section[data-testid="stSidebar"] * {
    color: #E5E7EB !important;
}

/* ===== INPUT BOXES (CLEAR & READABLE) ===== */
input, textarea {
    background: rgba(20, 25, 40, 0.9) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    border-radius: 10px !important;
}

/* ===== NUMBER INPUT ===== */
div[data-testid="stNumberInput"] input {
    background: rgba(20,25,40,0.9) !important;
    color: #FFFFFF !important;
}

/* ===== SELECT BOX (MOST IMPORTANT FIX) ===== */
div[data-baseweb="select"] > div {
    background: rgba(20,25,40,0.95) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
}

/* Selected value */
div[data-baseweb="select"] span {
    color: #FFFFFF !important;
}

/* Dropdown menu */
div[role="listbox"] {
    background: #0B0F1A !important;
    color: #FFFFFF !important;
}

/* Dropdown hover */
div[role="option"]:hover {
    background: rgba(79,156,249,0.2) !important;
}

/* ===== SLIDER ===== */
.stSlider span {
    color: #FFFFFF !important;
}

/* ===== LABELS ===== */
label {
    color: #A1A1AA !important;
    font-weight: 500;
}

/* ===== BUTTON ===== */
.stButton>button {
    background: linear-gradient(90deg, #4F9CF9, #22D3EE);
    color: white;
    border-radius: 12px;
    border: none;
}
.stButton>button:hover {
    box-shadow: 0 0 15px rgba(79,156,249,0.6);
    transform: scale(1.05);
}

/* ===== ALERT BOXES ===== */
.stAlert {
    background: rgba(20,25,40,0.8) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    color: white !important;
}

/* ===== REMOVE STREAMLIT DEFAULT ===== */
header {visibility:hidden;}
footer {visibility:hidden;}
#MainMenu {visibility:hidden;}

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────
@st.cache_resource
def load_models():
    model = joblib.load('models/xgboost_best.pkl')
    scaler = joblib.load('models/scaler.pkl')

    with open('models/feature_names.json', 'r') as f:
        features = json.load(f)

    return model, scaler, features


try:
    model, scaler, feature_names = load_models()
    import shap
    explainer = joblib.load("models/shap_explainer.pkl")
except Exception as e:
    st.error(f"Model not loaded properly: {e}")
    st.stop()


# ─────────────────────────────────────────
# PREPROCESS
# ─────────────────────────────────────────
def preprocess_for_prediction(data: dict):
    df = pd.DataFrame([data])

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    tenure = df['tenure'].iloc[0]
    monthly = df['MonthlyCharges'].iloc[0]
    total = df['TotalCharges'].iloc[0]

    df['avg_monthly_revenue'] = total / tenure if tenure > 0 else monthly

    df = pd.get_dummies(df)

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_names]

    df_scaled = scaler.transform(df)
    df_scaled = pd.DataFrame(df_scaled, columns=feature_names)

    return df_scaled


# ─────────────────────────────────────────
# UI
# ─────────────────────────────────────────
st.markdown("""
<h1 style="
text-align:center;
font-size:32px;
font-weight:700;
text-shadow:
0 0 10px rgba(79,156,249,0.7),
0 0 20px rgba(34,211,238,0.5);
">
🔍 Customer Churn Predictor
</h1>
""", unsafe_allow_html=True)

st.caption("AI-powered churn prediction with explainability")

# FORM
with st.form("predict_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
        total = st.number_input("Total Charges", 0.0, 10000.0, 800.0)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    with col3:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multi = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    submit = st.form_submit_button("Analyse Customer")


# ─────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────
if submit:
    data = {
        'tenure': tenure,
        'MonthlyCharges': monthly,
        'TotalCharges': total,
        'Contract': contract,
        'PaymentMethod': payment,
        'PaperlessBilling': paperless,
        'gender': gender,
        'SeniorCitizen': senior,
        'Partner': partner,
        'Dependents': dependents,
        'InternetService': internet,
        'PhoneService': phone,
        'MultipleLines': multi,
        'OnlineSecurity': security,
        'OnlineBackup': backup,
        'DeviceProtection': device,
        'TechSupport': tech,
        'StreamingTV': tv,
        'StreamingMovies': movies
    }

    X = preprocess_for_prediction(data)

    prediction = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]

    # 🔥 GLOW TITLE
    st.markdown(f"""
    <h2 style="text-align:center;color:white;
    text-shadow:0 0 15px rgba(79,156,249,0.7);">
    Churn Probability: {round(prob*100)}%
    </h2>
    """, unsafe_allow_html=True)

    fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=prob * 100,

    title={
        "text": "<b>Customer Churn Risk</b>",
        "font": {"size": 24, "color": "white"}
    },

    number={
        "suffix": "%",
        "font": {
            "size": 52,
            "color": "white"
        }
    },

    gauge={
        "axis": {
            "range": [0, 100],
            "tickcolor": "white"
        },

        "bar": {
            "color": "#4F9CF9",
            "thickness": 0.35
        },

        "steps": [
            {"range": [0,30], "color":"#22C55E"},
            {"range": [30,70], "color":"#FACC15"},
            {"range": [70,100], "color":"#EF4444"}
        ],

        "borderwidth":2,
        "bordercolor":"white"
    }
))

fig.update_layout(
    height=420,
    margin=dict(t=50,b=20,l=20,r=20),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="white")
)

st.plotly_chart(fig, use_container_width=True)
# SHAP
shap_values = explainer(X)
shap_vals = shap_values.values[0]

st.subheader("🔍 Why this prediction?")

def clean_name(f):
    return f.replace("_", " ")

factors = sorted(zip(feature_names, shap_vals), key=lambda x: abs(x[1]), reverse=True)[:5]

explanations = []
for f, v in factors:
    name = clean_name(f)

    if v > 0:
        txt = f"{name} increases churn risk"
        st.markdown(f"🔺 {txt}")
    else:
        txt = f"{name} reduces churn risk"
        st.markdown(f"🔻 {txt}")

    explanations.append(txt)

# 📊 Feature Impact
st.subheader("📊 Feature Impact")

colors = [
    "#EF4444" if v > 0 else "#22C55E"
    for _, v in factors
]

fig2 = go.Figure(
    go.Bar(
        x=[v for _, v in factors],
        y=[clean_name(f) for f, _ in factors],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for _, v in factors],
        textposition="outside"
    )
)

fig2.update_layout(
    title="Top Factors Affecting Churn Prediction",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="white", size=14),

    xaxis=dict(
        title="SHAP Value",
        color="white",
        gridcolor="rgba(255,255,255,0.10)",
        zerolinecolor="white"
    ),

    yaxis=dict(
        title="",
        color="white"
    ),

    height=450,
    margin=dict(l=20, r=20, t=50, b=20)
)
st.plotly_chart(fig2, use_container_width=True)

# SUMMARY
st.subheader("📌 Summary")
st.info("Driven by: " + ", ".join(explanations[:3]))

# ACTIONS
st.subheader("📋 Recommended Actions")

if prob > 0.7:
    st.error("🚨 High Risk")
    st.write("• Offer retention discount (10–20%)")
    st.write("• Assign dedicated support")
    st.write("• Contact within 24 hours")

elif prob > 0.3:
    st.warning("⚠️ Medium Risk")
    st.write("• Send engagement campaigns")
    st.write("• Offer personalized plans")

else:
    st.success("✅ Low Risk")
    st.write("• Maintain current experience")

    save_prediction(data, {
    "prediction": int(prediction),
    "probability": float(prob)
    })