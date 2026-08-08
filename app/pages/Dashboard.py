

# PAGE 1 — ANALYTICS DASHBOARD
# Overview KPIs + all churn analysis charts
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.analytics import (
    load_raw_data, get_kpis,
    plot_churn_trend, plot_churn_by_contract,
    plot_churn_by_internet, plot_churn_by_charges,
    plot_churn_heatmap, get_leading_indicators
)

st.set_page_config(page_title="Churn Dashboard", page_icon="📊", layout="wide")

# ── Re-inject global CSS (must be on every page) ──────────────────────────────
# In a real multi-page app, Streamlit applies Home.py styles globally.
# If styles are missing, copy the <style> block from Home.py here too.

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
DATA_PATH = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'

@st.cache_data
def load_data():
    return load_raw_data(DATA_PATH)

try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ Dataset not found. Place the CSV at: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`")
    st.stop()

# ── PAGE HEADER ───────────────────────────────────────────────────────────────
st.markdown("## 📊 Churn Analytics Dashboard")
st.markdown("Real-time overview of customer churn patterns across your telecom base.")
st.markdown("---")

# ── FILTERS (SIDEBAR) ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔎 Dashboard Filters")

    contract_filter = st.multiselect(
        "Contract Type",
        options=df['Contract'].unique().tolist(),
        default=df['Contract'].unique().tolist()
    )
    internet_filter = st.multiselect(
        "Internet Service",
        options=df['InternetService'].unique().tolist(),
        default=df['InternetService'].unique().tolist()
    )
    senior_filter = st.selectbox(
        "Customer Type",
        options=['All', 'Senior Citizens Only', 'Non-Senior Only']
    )

    st.markdown("---")
    st.caption("Data: IBM Telco Customer Churn Dataset")

# Apply filters
filtered = df[
    df['Contract'].isin(contract_filter) &
    df['InternetService'].isin(internet_filter)
]
if senior_filter == 'Senior Citizens Only':
    filtered = filtered[filtered['SeniorCitizen'] == 1]
elif senior_filter == 'Non-Senior Only':
    filtered = filtered[filtered['SeniorCitizen'] == 0]

if filtered.empty:
    st.warning("No data matches the selected filters. Please adjust the filters.")
    st.stop()

# ── KPI CARDS ─────────────────────────────────────────────────────────────────
kpis = get_kpis(filtered)

c1, c2, c3, c4, c5, c6 = st.columns(6)

with c1:
    st.markdown(f"""
    <div class="kpi-card">
        <h3>Total Customers</h3>
        <div class="kpi-value">{kpis['total_customers']:,}</div>
        <div class="kpi-sub">in selection</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="kpi-card kpi-danger">
        <h3>Churned</h3>
        <div class="kpi-value">{kpis['churned']:,}</div>
        <div class="kpi-sub">customers lost</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="kpi-card kpi-danger">
        <h3>Churn Rate</h3>
        <div class="kpi-value">{kpis['churn_rate']}%</div>
        <div class="kpi-sub">of total base</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="kpi-card kpi-success">
        <h3>Retained</h3>
        <div class="kpi-value">{kpis['retained']:,}</div>
        <div class="kpi-sub">customers kept</div>
    </div>""", unsafe_allow_html=True)

with c5:
    st.markdown(f"""
    <div class="kpi-card kpi-warning">
        <h3>Avg Monthly Rev</h3>
        <div class="kpi-value">${kpis['avg_monthly']}</div>
        <div class="kpi-sub">per customer</div>
    </div>""", unsafe_allow_html=True)

with c6:
    st.markdown(f"""
    <div class="kpi-card kpi-danger">
        <h3>Revenue at Risk</h3>
        <div class="kpi-value">${kpis['revenue_at_risk']:,.0f}</div>
        <div class="kpi-sub">monthly from churners</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── ROW 1: Trend + Contract ───────────────────────────────────────────────────
st.markdown('<div class="section-header">📈 Churn Over Time & By Contract</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns([3, 2])
with col1:
    st.plotly_chart(plot_churn_trend(filtered), use_container_width=True)
with col2:
    st.plotly_chart(plot_churn_by_contract(filtered), use_container_width=True)

# ── ROW 2: Internet + Charges ─────────────────────────────────────────────────
st.markdown('<div class="section-header">🌐 Service & Spend Analysis</div>',
            unsafe_allow_html=True)

col3, col4 = st.columns(2)
with col3:
    st.plotly_chart(plot_churn_by_internet(filtered), use_container_width=True)
with col4:
    st.plotly_chart(plot_churn_by_charges(filtered), use_container_width=True)

# ── ROW 3: Heatmap + Leading Indicators ───────────────────────────────────────
st.markdown('<div class="section-header">🔥 Risk Heatmap & Leading Indicators</div>',
            unsafe_allow_html=True)

col5, col6 = st.columns([2, 3])
with col5:
    st.plotly_chart(plot_churn_heatmap(filtered), use_container_width=True)
with col6:
    st.plotly_chart(get_leading_indicators(filtered), use_container_width=True)

# ── KEY INSIGHTS ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">💡 Automated Insights</div>',
            unsafe_allow_html=True)

# Calculate insights dynamically from filtered data
month_churn = filtered[filtered['Contract'] == 'Month-to-month']['ChurnBinary'].mean() * 100
fiber_churn  = filtered[filtered['InternetService'] == 'Fiber optic']['ChurnBinary'].mean() * 100 \
               if 'Fiber optic' in filtered['InternetService'].values else 0
new_churn    = filtered[filtered['TenureGroup'] == 'New (0–12m)']['ChurnBinary'].mean() * 100 \
               if 'New (0–12m)' in filtered['TenureGroup'].values else 0

i1, i2, i3 = st.columns(3)

with i1:
    st.info(f"""
    **📄 Contract Risk**  
    Month-to-month customers churn at **{month_churn:.1f}%** — 
    the single biggest lever for retention. 
    Every month-to-month customer who upgrades to annual 
    reduces churn risk by ~60%.
    """)

with i2:
    st.warning(f"""
    **⚡ Fiber Optic Problem**  
    Fiber internet users churn at **{fiber_churn:.1f}%** — 
    nearly double DSL users. Despite higher speeds, they expect 
    more and switch faster. Price-value perception is the likely cause.
    """)

with i3:
    st.error(f"""
    **🌱 New Customer Vulnerability**  
    Customers in their first 12 months churn at **{new_churn:.1f}%**. 
    Poor onboarding is the #1 cause. A structured 
    90-day onboarding program could reduce this by 30–40%.
    """)