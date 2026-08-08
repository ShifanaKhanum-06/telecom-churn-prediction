# src/analytics.py
# ─────────────────────────────────────────────────────────────────────────────
# CHURN INTELLIGENCE ANALYTICS ENGINE
# All analysis functions used across the dashboard pages
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ══════════════════════════════════════════════════════════════════════════════
# 0. DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw Telco dataset and add derived columns used across all pages.
    This is the ONLY place we load data — every page calls this function.
    """
    df = pd.read_csv(filepath)

    # Fix TotalCharges (stored as string in raw dataset)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)

    # Binary churn target
    df['ChurnBinary'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # ── Tenure Groups ─────────────────────────────────────────────────────────
    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 72],
        labels=['New (0–12m)', 'Growing (13–24m)', 'Established (25–48m)', 'Loyal (49–72m)'],
        include_lowest=True
    )

    # ── Value Segment ─────────────────────────────────────────────────────────
    # High-value: top 33% by total charges; Low-value: bottom 33%
    q33 = df['TotalCharges'].quantile(0.33)
    q66 = df['TotalCharges'].quantile(0.66)
    def value_segment(x):
        if x <= q33:   return 'Low Value'
        elif x <= q66: return 'Mid Value'
        else:          return 'High Value'
    df['ValueSegment'] = df['TotalCharges'].apply(value_segment)

    # ── Monthly Spend Category ────────────────────────────────────────────────
    df['SpendCategory'] = pd.cut(
        df['MonthlyCharges'],
        bins=[0, 35, 65, 120],
        labels=['Budget (<$35)', 'Standard ($35–65)', 'Premium (>$65)'],
        include_lowest=True
    )

    # ── Simulate Monthly Churn Trend (dataset has no dates) ───────────────────
    # We assign each customer a pseudo-month based on their row index.
    # In a real system this would be actual timestamps.
    np.random.seed(42)
    df['PseudoMonth'] = pd.date_range(start='2022-01-01', periods=len(df), freq='12h')
    df['Month'] = df['PseudoMonth'].dt.to_period('M').astype(str)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1. OVERVIEW KPIs
# ══════════════════════════════════════════════════════════════════════════════

def get_kpis(df: pd.DataFrame) -> dict:
    """
    Returns top-level KPI numbers for the dashboard header cards.
    """
    total      = len(df)
    churned    = df['ChurnBinary'].sum()
    churn_rate = churned / total * 100
    avg_tenure = df['tenure'].mean()
    avg_charge = df['MonthlyCharges'].mean()
    revenue_at_risk = df[df['Churn'] == 'Yes']['MonthlyCharges'].sum()

    return {
        'total_customers'  : total,
        'churned'          : int(churned),
        'churn_rate'       : round(churn_rate, 2),
        'retained'         : total - int(churned),
        'avg_tenure'       : round(avg_tenure, 1),
        'avg_monthly'      : round(avg_charge, 2),
        'revenue_at_risk'  : round(revenue_at_risk, 2),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. CHURN TREND OVER TIME
# ══════════════════════════════════════════════════════════════════════════════

def plot_churn_trend(df: pd.DataFrame) -> go.Figure:
    """
    Line chart: Monthly churn count + 3-month rolling average.
    Shows whether churn is increasing or decreasing over time.
    """
    monthly = (
        df.groupby('Month')['ChurnBinary']
          .agg(['sum', 'count'])
          .rename(columns={'sum': 'Churned', 'count': 'Total'})
          .reset_index()
    )
    monthly['ChurnRate'] = (monthly['Churned'] / monthly['Total'] * 100).round(2)
    monthly['Rolling3M'] = monthly['ChurnRate'].rolling(3, min_periods=1).mean().round(2)

    # Only show last 18 months for readability
    monthly = monthly.tail(18)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=monthly['Month'], y=monthly['Churned'],
        name='Churned Customers', marker_color='#ef4444', opacity=0.6
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=monthly['Month'], y=monthly['ChurnRate'],
        name='Churn Rate (%)', line=dict(color='#f97316', width=2.5),
        mode='lines+markers'
    ), secondary_y=True)

    fig.add_trace(go.Scatter(
        x=monthly['Month'], y=monthly['Rolling3M'],
        name='3M Rolling Avg', line=dict(color='#3b82f6', width=2, dash='dash'),
        mode='lines'
    ), secondary_y=True)

    fig.update_layout(
        title='📈 Monthly Churn Trend',
        xaxis_title='Month',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation='h', y=-0.2),
        hovermode='x unified',
        height=400
    )
    fig.update_yaxes(title_text='# Customers Churned', secondary_y=False, gridcolor='#e5e7eb')
    fig.update_yaxes(title_text='Churn Rate (%)', secondary_y=True)

    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 3. CHURN BY CONTRACT TYPE
# ══════════════════════════════════════════════════════════════════════════════

def plot_churn_by_contract(df: pd.DataFrame) -> go.Figure:
    """
    Grouped bar: Churned vs Retained count by contract type.
    Month-to-month contracts almost always have the highest churn.
    """
    contract_data = df.groupby(['Contract', 'Churn']).size().reset_index(name='Count')

    fig = px.bar(
        contract_data, x='Contract', y='Count', color='Churn',
        barmode='group',
        color_discrete_map={'Yes': '#ef4444', 'No': '#22c55e'},
        title='📄 Churn by Contract Type',
        labels={'Contract': 'Contract Type', 'Count': 'Number of Customers', 'Churn': 'Churned'}
    )
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=380, legend_title='Churned'
    )
    fig.update_xaxes(gridcolor='#e5e7eb')
    fig.update_yaxes(gridcolor='#e5e7eb')
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 4. CHURN RATE BY INTERNET SERVICE
# ══════════════════════════════════════════════════════════════════════════════

def plot_churn_by_internet(df: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar: Churn RATE (%) by internet service type.
    Fiber optic users churn much more than DSL — key business insight.
    """
    internet_churn = (
        df.groupby('InternetService')['ChurnBinary']
          .agg(['mean', 'sum', 'count'])
          .reset_index()
          .rename(columns={'mean': 'ChurnRate', 'sum': 'Churned', 'count': 'Total'})
    )
    internet_churn['ChurnRate'] = (internet_churn['ChurnRate'] * 100).round(2)

    colors = ['#3b82f6', '#ef4444', '#22c55e']
    fig = go.Figure(go.Bar(
        x=internet_churn['ChurnRate'],
        y=internet_churn['InternetService'],
        orientation='h',
        marker_color=colors[:len(internet_churn)],
        text=[f"{r}%" for r in internet_churn['ChurnRate']],
        textposition='outside'
    ))
    fig.update_layout(
        title='🌐 Churn Rate by Internet Service',
        xaxis_title='Churn Rate (%)',
        yaxis_title='Internet Service Type',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=320
    )
    fig.update_xaxes(gridcolor='#e5e7eb', range=[0, internet_churn['ChurnRate'].max() + 10])
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 5. CHURN BY MONTHLY CHARGES
# ══════════════════════════════════════════════════════════════════════════════

def plot_churn_by_charges(df: pd.DataFrame) -> go.Figure:
    """
    Box plot: Distribution of monthly charges for churned vs retained.
    Shows if high-paying customers churn more.
    """
    fig = go.Figure()

    for churn_val, color, label in [('No', '#22c55e', 'Retained'), ('Yes', '#ef4444', 'Churned')]:
        subset = df[df['Churn'] == churn_val]['MonthlyCharges']
        fig.add_trace(go.Box(
            y=subset, name=label,
            marker_color=color,
            boxmean='sd'  # Show mean + standard deviation
        ))

    fig.update_layout(
        title='💰 Monthly Charges: Churned vs Retained',
        yaxis_title='Monthly Charges ($)',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=380
    )
    fig.update_yaxes(gridcolor='#e5e7eb')
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 6. CHURN HEATMAP — TWO FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def plot_churn_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Heatmap: Churn rate at the intersection of Contract Type × Internet Service.
    Reveals the most dangerous customer combinations.
    """
    pivot = df.pivot_table(
        values='ChurnBinary',
        index='Contract',
        columns='InternetService',
        aggfunc='mean'
    ) * 100

    pivot = pivot.round(1)

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale='RdYlGn_r',   # Red = high churn, Green = low churn
        text=pivot.values,
        texttemplate='%{text}%',
        textfont={'size': 14},
        colorbar=dict(title='Churn Rate (%)')
    ))

    fig.update_layout(
        title='🔥 Churn Rate Heatmap: Contract × Internet Service',
        xaxis_title='Internet Service',
        yaxis_title='Contract Type',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=350
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 7. CUSTOMER SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def get_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary table: Churn rate + average revenue per segment.
    Used in the Segmentation page.
    """
    summary = df.groupby('ValueSegment').agg(
        Total_Customers  = ('ChurnBinary', 'count'),
        Churned          = ('ChurnBinary', 'sum'),
        Churn_Rate_Pct   = ('ChurnBinary', lambda x: round(x.mean() * 100, 2)),
        Avg_Monthly_Rev  = ('MonthlyCharges', lambda x: round(x.mean(), 2)),
        Avg_Tenure_Months= ('tenure', lambda x: round(x.mean(), 1))
    ).reset_index()
    summary = summary.sort_values('Churn_Rate_Pct', ascending=False)
    return summary


def plot_segment_churn(df: pd.DataFrame) -> go.Figure:
    """
    Donut chart per value segment showing churn proportion.
    """
    segments = df['ValueSegment'].unique()
    fig = make_subplots(
        rows=1, cols=len(segments),
        specs=[[{'type': 'domain'}] * len(segments)],
        subplot_titles=segments
    )

    colors_map = {'High Value': ['#22c55e', '#ef4444'],
                  'Mid Value':  ['#86efac', '#fca5a5'],
                  'Low Value':  ['#4ade80', '#f87171']}

    for i, seg in enumerate(segments, 1):
        sub = df[df['ValueSegment'] == seg]['ChurnBinary'].value_counts()
        retained = int(sub.get(0, 0))
        churned  = int(sub.get(1, 0))
        fig.add_trace(go.Pie(
            values=[retained, churned],
            labels=['Retained', 'Churned'],
            hole=0.55,
            marker_colors=colors_map.get(seg, ['#22c55e', '#ef4444']),
            name=seg
        ), row=1, col=i)

    fig.update_layout(
        title='👥 Churn Split by Customer Value Segment',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=370,
        legend=dict(orientation='h', y=-0.1)
    )
    return fig


def plot_tenure_churn(df: pd.DataFrame) -> go.Figure:
    """
    Funnel chart: How churn rate decreases as tenure increases.
    """
    tenure_data = df.groupby('TenureGroup', observed=True)['ChurnBinary'].agg(
        ['mean', 'count']
    ).reset_index()
    tenure_data.columns = ['TenureGroup', 'ChurnRate', 'Count']
    tenure_data['ChurnRate'] = (tenure_data['ChurnRate'] * 100).round(2)

    fig = px.bar(
        tenure_data, x='TenureGroup', y='ChurnRate',
        color='ChurnRate',
        color_continuous_scale='RdYlGn_r',
        text=[f"{r}%" for r in tenure_data['ChurnRate']],
        title='⏳ Churn Rate by Customer Tenure',
        labels={'TenureGroup': 'Customer Tenure', 'ChurnRate': 'Churn Rate (%)'}
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=380, coloraxis_showscale=False
    )
    fig.update_yaxes(gridcolor='#e5e7eb', range=[0, tenure_data['ChurnRate'].max() + 8])
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 8. LEADING INDICATORS (CORRELATION ANALYSIS)
# ══════════════════════════════════════════════════════════════════════════════

def get_leading_indicators(df: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar: Top features most correlated with churn.
    Uses point-biserial correlation (equivalent for binary target).
    Shows WHICH signals predict churn before it happens.
    """
    # Select numeric + binary columns
    numeric_df = df.copy()

    # Convert Yes/No cols to 1/0
    for col in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
                'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
        numeric_df[col] = numeric_df[col].map(
            {'Yes': 1, 'No': 0, 'No phone service': 0, 'No internet service': 0}
        )

    numeric_df['SeniorCitizen'] = numeric_df['SeniorCitizen'].astype(int)

    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen',
                    'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
                    'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

    correlations = {}
    for col in numeric_cols:
        try:
            corr = numeric_df[col].corr(numeric_df['ChurnBinary'])
            if not np.isnan(corr):
                correlations[col] = round(corr, 4)
        except Exception:
            pass

    corr_df = pd.DataFrame(list(correlations.items()), columns=['Feature', 'Correlation'])
    corr_df = corr_df.sort_values('Correlation', key=abs, ascending=True)

    colors = ['#ef4444' if c > 0 else '#22c55e' for c in corr_df['Correlation']]

    fig = go.Figure(go.Bar(
        x=corr_df['Correlation'],
        y=corr_df['Feature'],
        orientation='h',
        marker_color=colors,
        text=[f"{c:+.3f}" for c in corr_df['Correlation']],
        textposition='outside'
    ))

    fig.add_vline(x=0, line_width=1.5, line_color='#374151')

    fig.update_layout(
        title='📡 Leading Churn Indicators (Correlation with Churn)',
        xaxis_title='Correlation Coefficient  |  Red = Increases Churn  |  Green = Decreases Churn',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=500,
        xaxis=dict(gridcolor='#e5e7eb', range=[-0.5, 0.5])
    )
    return fig