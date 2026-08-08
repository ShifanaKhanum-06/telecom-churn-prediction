import streamlit as st
import requests
import plotly.express as px

# ── PAGE CONFIG ─────────────────────────────
st.set_page_config(page_title="Churn AI", layout="wide")

# ── CLEAN MODERN UI ─────────────────────────
st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #f9fafb;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Title */
h1 {
    font-size: 34px;
    font-weight: 700;
    color: #111827;
    text-align: center;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #6b7280;
    margin-bottom: 30px;
}

/* Card */
.card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.05);
    margin-bottom: 20px;
}

/* Inputs */
input, textarea {
    background-color: #f3f4f6 !important;
    color: black !important;
    border-radius: 8px;
}

/* Select */
.stSelectbox div {
    background-color: #f3f4f6 !important;
    color: black !important;
}

/* Button */
button[kind="primary"] {
    background-color: #2563eb !important;
    color: white !important;
    border-radius: 8px;
    font-weight: 600;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 15px;
}

/* Labels */
label {
    font-weight: 500;
    color: #374151 !important;
}

</style>
""", unsafe_allow_html=True)

# ── HEADER ─────────────────────────────────
st.markdown("<h1>Telecom Churn Intelligence</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Predict • Analyze • Prevent Customer Churn</p>", unsafe_allow_html=True)

# ── INPUT CARD ─────────────────────────────
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    gender = st.selectbox("Gender", ["Male", "Female"])

with col2:
    total_charges = st.number_input("Total Charges", 0.0, 10000.0, 800.0)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

st.markdown('</div>', unsafe_allow_html=True)

# ── BUTTON ─────────────────────────────────
if st.button("Analyze Customer"):

    data = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "gender": gender,
        "Contract": contract,
        "InternetService": internet
    }

    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=data)
        result = response.json()

        prediction = result["prediction"]
        prob = result["probability"]

        # ── RESULT CARD ─────────────────────
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Customer Analysis")

        c1, c2, c3 = st.columns(3)

        c1.metric("Risk %", f"{prob*100:.1f}%")

        if prob > 0.75:
            risk = "High"
        elif prob > 0.4:
            risk = "Medium"
        else:
            risk = "Low"

        c2.metric("Risk Level", risk)
        c3.metric("Prediction", "Churn" if prediction else "Stay")

        st.markdown('</div>', unsafe_allow_html=True)

        # ── CHART ───────────────────────────
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Probability Breakdown")

        fig = px.bar(
            x=["Stay", "Churn"],
            y=[1 - prob, prob],
            color=["Stay", "Churn"],
            color_discrete_map={
                "Stay": "#10b981",
                "Churn": "#ef4444"
            }
        )

        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── INSIGHT ─────────────────────────
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Recommendation")

        if prediction:
            st.error("High churn risk — apply retention strategies")
        else:
            st.success("Customer stable — maintain engagement")

        st.markdown('</div>', unsafe_allow_html=True)

    except Exception as e:
        st.error("Backend not running")
        st.code(str(e))