"""
Global CSS styles for Churn Intelligence System
Use:
st.markdown(get_global_css(), unsafe_allow_html=True)
"""

def get_global_css():
    return """
<style>

/* ===== BASE ===== */
html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0B0F1A, #121826);
    color: #FFFFFF;
    font-family: 'Segoe UI', sans-serif;
}

/* ===== GLASS CARD ===== */
.glass-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    backdrop-filter: blur(12px);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
    transition: 0.25s ease;
}

.glass-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
}

/* ===== KPI ===== */
.kpi-card {
    background: rgba(255,255,255,0.05);
    border-left: 4px solid #4F9CF9;
    padding: 15px;
    border-radius: 12px;
}

.kpi-card.green { border-left-color: #22C55E; }
.kpi-card.yellow { border-left-color: #FACC15; }
.kpi-card.red { border-left-color: #EF4444; }

.kpi-label {
    color: #A1A1AA;
    font-size: 12px;
}

.kpi-value {
    font-size: 28px;
    font-weight: bold;
}

/* ===== ACTION CARD ===== */
.action-card {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 10px;
    border-left: 4px solid;
}

.action-card.high { border-color: #EF4444; }
.action-card.medium { border-color: #FACC15; }
.action-card.low { border-color: #22C55E; }

/* ===== FEATURE CARD ===== */
.feature-card {
    background: rgba(255,255,255,0.05);
    padding: 10px;
    border-radius: 10px;
    margin-bottom: 8px;
}

/* ===== RESULT ===== */
.result-hero {
    padding: 30px;
    text-align: center;
    border-radius: 20px;
}

.result-hero.low { border: 2px solid #22C55E; }
.result-hero.medium { border: 2px solid #FACC15; }
.result-hero.high { border: 2px solid #EF4444; }

.result-percent {
    font-size: 50px;
    font-weight: bold;
}

/* ===== BUTTON ===== */
.stButton button {
    background: #4F9CF9 !important;
    color: white !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
}

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: #0B0F1A;
}

</style>
"""


# ===== HELPERS =====

def section_header(title):
    return f"<h3 style='margin-bottom:10px;'>{title}</h3>"


def kpi_card(label, value):
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
    </div>
    """


def action_card(title, body, level="medium"):
    return f"""
    <div class="action-card {level}">
        <b>{title}</b><br>
        <small>{body}</small>
    </div>
    """


def feature_card(name, desc):
    return f"""
    <div class="feature-card">
        <b>{name}</b><br>
        <small>{desc}</small>
    </div>
    """


def risk_badge(level):
    return f"<b>{level.upper()} RISK</b>"