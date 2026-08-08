# app/pages/3_👥_Segmentation.py
# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — CUSTOMER SEGMENTATION
# Value segments, tenure cohorts, spend analysis
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.analytics import (
    load_raw_data,
    get_segment_summary, plot_segment_churn, plot_tenure_churn
)

st.set_page_config(page_title="Customer Segmentation", page_icon="👥", layout="wide")

DATA_PATH = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'

@st.cache_data
def load_data():
    return load_raw_data(DATA_PATH)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`")
    st.stop()


# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("## 👥 Customer Segmentation")
st.markdown("Understand which customer groups are most at risk — and most valuable.")
st.markdown("---")

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📦 Value Segments", "⏳ Tenure Cohorts", "🔁 Service Stickiness"])

# ── TAB 1: VALUE SEGMENTS ─────────────────────────────────────────────────────
with tab1:
    st.markdown("#### How does churn differ between High, Mid, and Low value customers?")
    st.caption("Value is measured by Total Charges (lifetime spend). High value = top 33%.")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.plotly_chart(plot_segment_churn(df), use_container_width=True)

    with col2:
        summary_df = get_segment_summary(df)
        st.markdown("**Segment Summary Table**")

        # Format for display
        display_df = summary_df.rename(columns={
            'ValueSegment':       'Segment',
            'Total_Customers':    'Customers',
            'Churned':            'Lost',
            'Churn_Rate_Pct':     'Churn %',
            'Avg_Monthly_Rev':    'Avg Rev/Mo',
            'Avg_Tenure_Months':  'Avg Tenure'
        })
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                'Churn %':    st.column_config.ProgressColumn(
                    'Churn %', min_value=0, max_value=100, format='%.1f%%'
                ),
                'Avg Rev/Mo': st.column_config.NumberColumn('Avg Rev/Mo', format='$%.2f'),
            }
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Key insight
        high_val = summary_df[summary_df['ValueSegment'] == 'High Value']
        low_val  = summary_df[summary_df['ValueSegment'] == 'Low Value']

        if not high_val.empty and not low_val.empty:
            hv_churn = float(high_val['Churn_Rate_Pct'].values[0])
            hv_rev   = float(high_val['Avg_Monthly_Rev'].values[0])
            lv_churn = float(low_val['Churn_Rate_Pct'].values[0])

            if hv_churn > lv_churn:
                st.error(f"""
                ⚠️ **Alert:** High-value customers churn at **{hv_churn:.1f}%** vs 
                {lv_churn:.1f}% for low-value. You are losing your most 
                profitable customers at a disproportionate rate. 
                Revenue impact: **${hv_rev:.0f}/customer/month**.
                """)
            else:
                st.success(f"""
                ✅ High-value customers ({hv_churn:.1f}% churn) are actually MORE stable 
                than low-value ({lv_churn:.1f}% churn). Retention efforts are working 
                for your top-revenue segment.
                """)

# ── TAB 2: TENURE COHORTS ─────────────────────────────────────────────────────
with tab2:
    st.markdown("#### How does churn change as customers get older?")
    st.caption("Tenure groups: New (0–12m), Growing (13–24m), Established (25–48m), Loyal (49–72m)")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_tenure_churn(df), use_container_width=True)

    with col2:
        # Scatter: tenure vs monthly charges, colored by churn
        sample = df.sample(min(1000, len(df)), random_state=42)
        fig_scatter = px.scatter(
            sample, x='tenure', y='MonthlyCharges',
            color='Churn',
            color_discrete_map={'Yes': '#ef4444', 'No': '#22c55e'},
            opacity=0.6,
            title='Tenure vs Monthly Charges (colored by Churn)',
            labels={'tenure': 'Tenure (months)', 'MonthlyCharges': 'Monthly Charges ($)'}
        )
        fig_scatter.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            height=380
        )
        fig_scatter.update_xaxes(gridcolor='#e5e7eb')
        fig_scatter.update_yaxes(gridcolor='#e5e7eb')
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Cohort survival table
    st.markdown("**Cohort Survival Summary**")
    tenure_summary = df.groupby('TenureGroup', observed=True).agg(
        Customers       = ('ChurnBinary', 'count'),
        Churned         = ('ChurnBinary', 'sum'),
        Churn_Rate      = ('ChurnBinary', lambda x: f"{x.mean()*100:.1f}%"),
        Avg_Monthly_Rev = ('MonthlyCharges', lambda x: f"${x.mean():.2f}"),
        Avg_Tenure      = ('tenure', lambda x: f"{x.mean():.1f}m")
    ).reset_index()
    tenure_summary.columns = ['Tenure Group', 'Customers', 'Churned', 'Churn Rate',
                               'Avg Monthly Rev', 'Avg Tenure']
    st.dataframe(tenure_summary, use_container_width=True, hide_index=True)

    st.info("""
    💡 **The J-curve of churn:** Churn is highest in the first 12 months, 
    drops sharply at 12–24 months, and becomes very low after 48 months. 
    **The first 90 days are the most critical.** If you can get a customer 
    to 12 months, they are 3× more likely to stay long-term.
    """)


# ── TAB 3: SERVICE STICKINESS ─────────────────────────────────────────────────
with tab3:
    st.markdown("#### Which services keep customers? Which services are correlated with churn?")
    st.caption("Services with low churn rate when active = 'sticky' services worth promoting.")

    # Calculate churn rate for each service (Yes vs No)
    services = [
        'OnlineSecurity', 'TechSupport', 'OnlineBackup',
        'DeviceProtection', 'StreamingTV', 'StreamingMovies', 'MultipleLines'
    ]

    stickiness_data = []
    for svc in services:
        if svc in df.columns:
            yes_churn = df[df[svc] == 'Yes']['ChurnBinary'].mean() * 100
            no_churn  = df[df[svc] == 'No']['ChurnBinary'].mean() * 100
            stickiness_data.append({
                'Service':         svc,
                'Churn_With_Svc':  round(yes_churn, 1),
                'Churn_Without':   round(no_churn, 1),
                'Retention_Boost': round(no_churn - yes_churn, 1)
            })

    svc_df = pd.DataFrame(stickiness_data).sort_values('Retention_Boost', ascending=False)

    col1, col2 = st.columns(2)

    with col1:
        # Grouped bar: With vs Without service
        fig_svc = go.Figure()
        fig_svc.add_trace(go.Bar(
            name='Churn WITH service',
            x=svc_df['Service'], y=svc_df['Churn_With_Svc'],
            marker_color='#22c55e'
        ))
        fig_svc.add_trace(go.Bar(
            name='Churn WITHOUT service',
            x=svc_df['Service'], y=svc_df['Churn_Without'],
            marker_color='#ef4444'
        ))
        fig_svc.update_layout(
            barmode='group',
            title='Service Adoption vs Churn Rate',
            yaxis_title='Churn Rate (%)',
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            height=400,
            legend=dict(orientation='h', y=-0.15)
        )
        fig_svc.update_yaxes(gridcolor='#e5e7eb')
        st.plotly_chart(fig_svc, use_container_width=True)

    with col2:
        # Retention boost chart
        fig_boost = go.Figure(go.Bar(
            x=svc_df['Retention_Boost'],
            y=svc_df['Service'],
            orientation='h',
            marker_color=['#22c55e' if v > 0 else '#ef4444' for v in svc_df['Retention_Boost']],
            text=[f"{v:+.1f}pp" for v in svc_df['Retention_Boost']],
            textposition='outside'
        ))
        fig_boost.add_vline(x=0, line_width=1.5, line_color='#374151')
        fig_boost.update_layout(
            title='Churn Reduction from Adopting Service',
            xaxis_title='Churn Rate Reduction (percentage points)',
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            height=400
        )
        fig_boost.update_xaxes(gridcolor='#e5e7eb')
        st.plotly_chart(fig_boost, use_container_width=True)

    # Summary table
    st.markdown("**Service Stickiness Summary**")
    display_svc = svc_df.rename(columns={
        'Service':         'Service',
        'Churn_With_Svc':  'Churn Rate (with service)',
        'Churn_Without':   'Churn Rate (without service)',
        'Retention_Boost': 'Retention Lift (pp)'
    })
    st.dataframe(display_svc, use_container_width=True, hide_index=True)

    # Top insight
    if not svc_df.empty:
        top_svc  = svc_df.iloc[0]
        top_name = top_svc['Service']
        top_lift = top_svc['Retention_Boost']
        st.success(f"""
        🏆 **Most Sticky Service: {top_name}**  
        Customers WITH {top_name} churn {top_lift:.1f} percentage points less than those without.  
        **Action:** Offer {top_name} as a free 30-day trial to at-risk customers.
        """)