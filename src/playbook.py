# src/playbook.py
# ─────────────────────────────────────────────────────────────────────────────
# CHURN PLAYBOOK ENGINE — ROOT CAUSE ANALYSIS + ACTION SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# DATA CLASSES (clean structure for passing results around)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class RootCause:
    """A single reason contributing to a customer's churn risk."""
    factor:      str    # e.g., "Month-to-month contract"
    impact:      str    # "High" / "Medium" / "Low"
    direction:   str    # "↑ Increases churn" or "↓ Decreases churn"
    explanation: str    # Human-readable explanation
    shap_value:  float  # Raw SHAP value


@dataclass
class PlaybookAction:
    """A single recommended action from the churn playbook."""
    priority:    str   # "URGENT" / "RECOMMENDED" / "OPTIONAL"
    action:      str   # Short action title
    detail:      str   # Full explanation of what to do
    team:        str   # Which team should act
    deadline:    str   # When to act
    icon:        str   # Emoji for display


@dataclass
class CustomerAnalysis:
    """Full analysis output for a single customer."""
    churn_probability: float
    risk_level:        str
    root_causes:       List[RootCause]
    actions:           List[PlaybookAction]
    summary:           str


# ══════════════════════════════════════════════════════════════════════════════
# ROOT CAUSE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

# Human-readable explanations for each feature (maps feature name → explanation)
FEATURE_EXPLANATIONS = {
    # Contract-related
    'Contract_Month-to-month':
        'Customer is on a month-to-month contract — easiest to leave at any time.',
    'Contract_One year':
        'Customer is on a one-year contract — moderate commitment.',
    'Contract_Two year':
        'Customer is on a two-year contract — high commitment, low churn risk.',

    # Tenure
    'tenure':
        'Customer tenure (time with company). Longer tenure → lower churn risk.',

    # Charges
    'MonthlyCharges':
        'Monthly bill amount. Higher charges frustrate customers and drive churn.',
    'TotalCharges':
        'Total amount paid. High total charges indicate a long-term customer.',
    'avg_monthly_revenue':
        'Average revenue per month. High average with short tenure = risky.',

    # Internet
    'InternetService_Fiber optic':
        'Fiber optic customers churn at nearly 2× the rate of DSL users.',
    'InternetService_DSL':
        'DSL internet service. Relatively stable customer group.',
    'InternetService_No':
        'No internet service. Very low churn risk for this group.',

    # Security & Support
    'OnlineSecurity_No':
        'No online security add-on. Customers without security services churn more.',
    'OnlineSecurity_Yes':
        'Has online security. Reduces churn risk (sticky service).',
    'TechSupport_No':
        'No tech support service. Unresolved issues accelerate churn.',
    'TechSupport_Yes':
        'Has tech support. Retention benefit — customers feel supported.',

    # Payment
    'PaymentMethod_Electronic check':
        'Pays by electronic check — the payment method most correlated with churn.',
    'PaymentMethod_Credit card (automatic)':
        'Automatic credit card payment — more stable, less churn.',
    'PaymentMethod_Bank transfer (automatic)':
        'Automatic bank transfer — stable payment method.',

    # Paperless
    'PaperlessBilling_1':
        'Paperless billing is associated with higher churn (digital-first, deal-switchers).',

    # Personal
    'Partner_0':
        'No partner — single customers churn slightly more.',
    'Dependents_0':
        'No dependents — customers without family plans are easier to leave.',
    'SeniorCitizen':
        'Senior citizen status. Slight correlation with churn.',

    # Tenure groups
    'tenure_group_New':
        'New customer (< 12 months). Highest churn risk — hasn\'t built loyalty yet.',
    'tenure_group_Mid':
        'Growing customer (13–24 months). Moderate loyalty, some churn risk.',

    # Streaming
    'StreamingTV_Yes':
        'Has streaming TV. Engaged with services — moderate retention effect.',
    'StreamingMovies_Yes':
        'Has streaming movies. Service engagement helps retention.',
    'OnlineBackup_No':
        'No online backup. Missing service = less stickiness.',
    'DeviceProtection_No':
        'No device protection. Missing service = less stickiness.',
}


def interpret_shap_values(
    shap_values: np.ndarray,
    feature_names: List[str],
    feature_values: np.ndarray,
    top_n: int = 6
) -> List[RootCause]:
    """
    Convert raw SHAP values into human-readable root causes.

    Args:
        shap_values:   1D array of SHAP values for one customer
        feature_names: List of feature names (must match shap_values order)
        feature_values: Actual feature values for this customer
        top_n:         How many top causes to return

    Returns:
        List of RootCause objects, sorted by absolute impact (largest first)
    """
    causes = []

    # Pair each feature with its SHAP value and sort by absolute magnitude
    pairs = sorted(
        zip(feature_names, shap_values, feature_values),
        key=lambda x: abs(x[1]),
        reverse=True
    )

    for feat_name, shap_val, feat_val in pairs[:top_n]:
        if abs(shap_val) < 0.001:
            continue  # Skip negligible contributions

        # Determine impact tier
        abs_val = abs(shap_val)
        if abs_val > 0.15:    impact = 'High'
        elif abs_val > 0.07:  impact = 'Medium'
        else:                 impact = 'Low'

        # Direction
        direction = '↑ Increases churn risk' if shap_val > 0 else '↓ Decreases churn risk'

        # Human-readable explanation (look up from dictionary, or generate generic)
        explanation = FEATURE_EXPLANATIONS.get(
            feat_name,
            f'Feature "{feat_name}" (value={feat_val:.2f}) contributes to churn prediction.'
        )

        causes.append(RootCause(
            factor=feat_name.replace('_', ' ').replace('Contract ', '').replace('InternetService ', ''),
            impact=impact,
            direction=direction,
            explanation=explanation,
            shap_value=float(shap_val)
        ))

    return causes


def generate_root_cause_summary(causes: List[RootCause], probability: float) -> str:
    """
    Generate a 2–3 sentence business-readable summary of WHY a customer might churn.
    """
    high_causes   = [c for c in causes if c.impact == 'High'   and c.shap_value > 0]
    medium_causes = [c for c in causes if c.impact == 'Medium' and c.shap_value > 0]
    positive      = [c for c in causes if c.shap_value < 0]

    risk_word = {
        probability < 0.3:  'low',
        probability < 0.6:  'moderate',
        probability >= 0.6: 'high'
    }.get(True, 'moderate')

    lines = []
    lines.append(
        f"This customer has a **{risk_word} churn risk** ({probability*100:.1f}% probability)."
    )

    if high_causes:
        factors = ', '.join([f.factor for f in high_causes[:2]])
        lines.append(
            f"The primary drivers are: **{factors}** — these strongly increase churn likelihood."
        )
    elif medium_causes:
        factors = ', '.join([f.factor for f in medium_causes[:2]])
        lines.append(f"Moderate risk factors include: **{factors}**.")

    if positive:
        retaining = positive[0].factor
        lines.append(
            f"The retention anchor is **{retaining}**, which is working in favor of keeping this customer."
        )

    return ' '.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# CHURN PLAYBOOK ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def generate_playbook_actions(customer: dict, probability: float) -> List[PlaybookAction]:
    """
    Rule-based action engine.
    Takes customer profile + churn probability → outputs ranked action list.

    Rules are evaluated in priority order. Multiple rules can fire at once.

    Args:
        customer:    dict of raw customer values (from form input)
        probability: churn probability (0–1) from the ML model
    """
    actions = []
    p = probability

    contract    = customer.get('Contract', '')
    tenure      = float(customer.get('tenure', 0))
    monthly     = float(customer.get('MonthlyCharges', 0))
    internet    = customer.get('InternetService', '')
    security    = customer.get('OnlineSecurity', '')
    tech_supp   = customer.get('TechSupport', '')
    payment     = customer.get('PaymentMethod', '')
    streaming   = customer.get('StreamingTV', '')
    backup      = customer.get('OnlineBackup', '')

    # Value classification
    if monthly > 80:
        value_tier = 'high'
    elif monthly > 45:
        value_tier = 'medium'
    else:
        value_tier = 'low'

    # ── RULE 1: High-probability churn (any customer) ─────────────────────────
    if p >= 0.70:
        actions.append(PlaybookAction(
            priority='URGENT',
            action='Immediate Retention Call',
            detail='Customer has >70% churn probability. Assign a retention specialist to call within 24 hours. Offer personalised discount or free service upgrade. Do NOT send automated email — this requires human contact.',
            team='Retention Team',
            deadline='Within 24 hours',
            icon='🚨'
        ))

    # ── RULE 2: Month-to-month contract ──────────────────────────────────────
    if 'Month-to-month' in contract:
        if p >= 0.5:
            actions.append(PlaybookAction(
                priority='URGENT',
                action='Offer Annual Contract Upgrade',
                detail='Customer is on month-to-month — highest churn risk contract. Offer 15–20% discount to upgrade to 1-year or 2-year contract. Frame as "lock in your current rate." Customers who upgrade reduce churn probability by ~60%.',
                team='Sales / Account Management',
                deadline='Within 48 hours',
                icon='📄'
            ))
        else:
            actions.append(PlaybookAction(
                priority='RECOMMENDED',
                action='Gentle Contract Upsell',
                detail='Customer is on month-to-month. Consider including an annual plan comparison in the next billing cycle email. Highlight cost savings. No aggressive push needed at this probability.',
                team='Marketing',
                deadline='Next billing cycle',
                icon='📄'
            ))

    # ── RULE 3: High-value customer at any risk ───────────────────────────────
    if value_tier == 'high' and p >= 0.4:
        actions.append(PlaybookAction(
            priority='URGENT',
            action='Assign Dedicated Account Manager',
            detail=f'Customer pays ${monthly:.0f}/month (high-value). Revenue at risk: ~${monthly * 12:.0f}/year. Assign a named account manager. Set up proactive quarterly check-in calls. Make this customer feel like a VIP, not just a number.',
            team='Enterprise / VIP Team',
            deadline='Within 48 hours',
            icon='👑'
        ))

    # ── RULE 4: New customer (< 12 months) ────────────────────────────────────
    if tenure < 12 and p >= 0.4:
        actions.append(PlaybookAction(
            priority='RECOMMENDED',
            action='Onboarding Health Check',
            detail='Customer is relatively new (<12 months). High churn in this group often means poor onboarding experience. Send personalised "How is everything going?" email. Offer a free 30-minute setup/support call to ensure they are getting value.',
            team='Customer Success',
            deadline='Within 3 days',
            icon='🌱'
        ))

    # ── RULE 5: No online security ────────────────────────────────────────────
    if 'No' in str(security) and 'fiber' in internet.lower() or 'DSL' in internet:
        actions.append(PlaybookAction(
            priority='RECOMMENDED',
            action='Offer Security Bundle (Free Trial)',
            detail='Customer does not have Online Security. Offer a 2-month free trial of the security bundle. Customers who add sticky services (security, backup) have 35% lower churn. Frame as a free gift, not a sales pitch.',
            team='Product / Upsell Team',
            deadline='Within 1 week',
            icon='🔐'
        ))

    # ── RULE 6: No tech support ────────────────────────────────────────────────
    if 'No' in str(tech_supp) and p >= 0.5:
        actions.append(PlaybookAction(
            priority='RECOMMENDED',
            action='Proactive Tech Support Outreach',
            detail='Customer has no tech support service. Customers without support churn more because unresolved issues build frustration silently. Proactively reach out: "Is everything working well for you?" and offer a free 1-month TechSupport trial.',
            team='Support Team',
            deadline='Within 1 week',
            icon='🛠️'
        ))

    # ── RULE 7: Electronic check payment ──────────────────────────────────────
    if 'Electronic check' in payment and p >= 0.4:
        actions.append(PlaybookAction(
            priority='RECOMMENDED',
            action='Switch to Automatic Payment Incentive',
            detail='Customer pays by electronic check — most correlated payment method with churn. Offer $5/month discount to switch to automatic bank transfer or credit card. Customers on auto-pay have 28% lower churn and also reduce payment failures.',
            team='Billing / Finance Team',
            deadline='Next billing cycle',
            icon='💳'
        ))

    # ── RULE 8: Fiber optic + high charges ────────────────────────────────────
    if internet == 'Fiber optic' and monthly > 70:
        actions.append(PlaybookAction(
            priority='RECOMMENDED',
            action='Fiber Value Review',
            detail=f'Customer uses Fiber optic and pays ${monthly:.0f}/month. Fiber users have the highest churn rate (~42%). Review if they are on the right plan for their usage. Consider offering a speed downgrade at lower cost, or an upgrade with added services at same price.',
            team='Customer Success',
            deadline='Within 2 weeks',
            icon='⚡'
        ))

    # ── RULE 9: Loyal customer (stable) ───────────────────────────────────────
    if tenure >= 48 and p < 0.3:
        actions.append(PlaybookAction(
            priority='OPTIONAL',
            action='Loyalty Recognition Reward',
            detail='Customer has been with you for 4+ years and shows low churn risk. This is a great time to send a loyalty appreciation gift or badge: "Thank you for 4 years!" Small gestures build emotional loyalty and prevent future churn proactively.',
            team='Marketing / CX',
            deadline='This quarter',
            icon='🏆'
        ))

    # ── RULE 10: No streaming + internet customer ──────────────────────────────
    if ('No' in str(streaming)) and internet != 'No' and p >= 0.3:
        actions.append(PlaybookAction(
            priority='OPTIONAL',
            action='Content Service Upsell',
            detail='Customer has internet but no streaming services. Customers with more services churn less (higher switching cost). Offer a 1-month free streaming TV trial. Include in monthly bill insert or app notification.',
            team='Marketing',
            deadline='Next marketing campaign',
            icon='📺'
        ))

    # ── FALLBACK: Low risk customer ────────────────────────────────────────────
    if not actions:
        actions.append(PlaybookAction(
            priority='OPTIONAL',
            action='Maintain Current Experience',
            detail='This customer shows low churn risk. No immediate action required. Continue standard service quality and include in regular NPS survey cycle.',
            team='Customer Success',
            deadline='Quarterly',
            icon='✅'
        ))

    # Sort by priority: URGENT → RECOMMENDED → OPTIONAL
    priority_order = {'URGENT': 0, 'RECOMMENDED': 1, 'OPTIONAL': 2}
    actions.sort(key=lambda a: priority_order[a.priority])

    return actions


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION HISTORY TRACKER
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
from datetime import datetime

HISTORY_FILE = 'data/prediction_history.csv'


def save_prediction(customer_data: dict, result: dict):
    """
    Append a new prediction to the history CSV file.
    Creates file if it doesn't exist.
    """
    row = {
        'timestamp':         datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'tenure':            customer_data.get('tenure'),
        'monthly_charges':   customer_data.get('MonthlyCharges'),
        'contract':          customer_data.get('Contract'),
        'internet':          customer_data.get('InternetService'),
        'churn_prediction':  result.get('churn_prediction'),
        'churn_probability': result.get('churn_probability'),
        'risk_level':        result.get('risk_level'),
    }
    df_row = pd.DataFrame([row])

    if os.path.exists(HISTORY_FILE):
        df_row.to_csv(HISTORY_FILE, mode='a', header=False, index=False)
    else:
        df_row.to_csv(HISTORY_FILE, index=False)


def load_prediction_history() -> pd.DataFrame:
    """
    Load prediction history from CSV. Returns empty DataFrame if file doesn't exist.
    """
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=[
        'timestamp', 'tenure', 'monthly_charges', 'contract',
        'internet', 'churn_prediction', 'churn_probability', 'risk_level'
    ])


def plot_history_trend(history_df: pd.DataFrame) -> go.Figure:
    """
    Line chart of prediction history: probability over time.
    """
    import plotly.graph_objects as go

    if history_df.empty:
        fig = go.Figure()
        fig.update_layout(title='No prediction history yet.')
        return fig

    history_df['timestamp'] = pd.to_datetime(history_df['timestamp'])
    history_df = history_df.sort_values('timestamp')

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history_df['timestamp'],
        y=history_df['churn_probability'] * 100,
        mode='lines+markers',
        line=dict(color='#3b82f6', width=2),
        marker=dict(
            color=['#ef4444' if v > 0.6 else '#f97316' if v > 0.3 else '#22c55e'
                   for v in history_df['churn_probability']],
            size=8
        ),
        name='Churn Probability (%)',
        hovertemplate='<b>%{x}</b><br>Probability: %{y:.1f}%<extra></extra>'
    ))

    fig.add_hline(y=60, line_dash='dash', line_color='#ef4444',
                  annotation_text='High Risk Threshold', annotation_position='top right')
    fig.add_hline(y=30, line_dash='dash', line_color='#22c55e',
                  annotation_text='Low Risk Threshold', annotation_position='bottom right')

    fig.update_layout(
        title='📜 Prediction History',
        xaxis_title='Time', yaxis_title='Churn Probability (%)',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=380, yaxis=dict(range=[0, 105], gridcolor='#e5e7eb')
    )
    return fig