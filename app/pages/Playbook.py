# app/pages/4_📋_Playbook.py
# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — CHURN PLAYBOOK & PREDICTION HISTORY
# Strategy library + prediction tracking
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.playbook import load_prediction_history, plot_history_trend

st.set_page_config(page_title="Churn Playbook", page_icon="📋", layout="wide")

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("## 📋 Churn Playbook")
st.markdown("Action-based strategies for every churn scenario. Use this as your retention team's handbook.")
st.markdown("---")

tab1, tab2 = st.tabs(["🎮 Strategy Playbook", "📜 Prediction History"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: STRATEGY PLAYBOOK (complete reference library)
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("#### The complete churn response playbook — organised by scenario")
    st.caption("Each scenario maps to a customer profile. Use in combination with the Predict page.")

    # ── SCENARIO 1 ────────────────────────────────────────────────────────────
    with st.expander("🚨 Scenario 1 — High Probability Churn (>70%)", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Profile:**  
            Any customer with churn probability above 70%.
            Urgency is maximum — they are likely already searching alternatives.
            
            **Root Cause Signal:**  
            Usually a combination of: month-to-month contract + high charges + no support services.
            
            **Response Window:**  
            ⏰ **24 hours maximum**. After 48 hours, 60% of high-probability churners 
            have already begun switching process.
            """)
        with col2:
            st.markdown("""
            **Action Steps:**
            1. 📞 **Personal retention call** — no automated emails
            2. 💸 Offer **10–20% discount** on current plan for 6 months
            3. 🎁 Add **one free service** (security, tech support, backup)  
            4. 📄 Offer **contract lock-in**: "Lock in this discounted rate for 12 months"
            5. 📝 If call fails — schedule follow-up in 3 days before they fully churn
            
            **Expected Outcome:** 30–45% conversion rate on this intervention.
            """)
        st.divider()
        st.markdown("**Metrics to Track:**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Intervention Success Rate Target", "35%+")
        m2.metric("Revenue Saved / Recovered", "> Cost of Discount")
        m3.metric("Response Time SLA", "< 24 hours")

    # ── SCENARIO 2 ────────────────────────────────────────────────────────────
    with st.expander("📄 Scenario 2 — Month-to-Month Contract Customers"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Profile:**  
            Month-to-month contract with any level of churn risk.
            These customers can leave with ZERO notice or penalty.
            
            **Why it matters:**  
            42% of all churned customers were on month-to-month contracts.
            Converting just 20% of them to annual contracts reduces overall 
            churn by ~8 percentage points.
            
            **Root Cause:**  
            No switching cost. Treating the service as temporary.
            """)
        with col2:
            st.markdown("""
            **Action Steps:**
            1. 📊 Show **cost comparison**: "Monthly vs Annual — you save $X"
            2. 🔒 Frame as price protection: "Lock in your current rate before prices change"
            3. 🎯 Target month-to-month customers in months 3, 6, and 11 (decision points)
            4. 💌 Send personalised email: "You've been with us for X months. Here's a loyalty offer."
            5. 📱 Use in-app notifications at billing time (highest intent moment)
            
            **Never say:** "Upgrade your plan." **Always say:** "Lock in your savings."
            """)

    # ── SCENARIO 3 ────────────────────────────────────────────────────────────
    with st.expander("👑 Scenario 3 — High-Value Customer at Risk"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Profile:**  
            Monthly charges > $80 AND churn probability > 40%.
            These are VIP customers. Losing one = losing $960–$1,500+/year.
            
            **Why they churn:**  
            High-paying customers have high expectations. A single 
            unresolved support issue or billing mistake can trigger churn.
            """)
        with col2:
            st.markdown("""
            **Action Steps:**
            1. 👤 Assign a **named account manager** — no call centre routing
            2. 📅 Set up **quarterly proactive calls**: "How is everything going?"
            3. 🎁 Send a **loyalty gift**: early access to new features, or literal gift
            4. 🔧 Priority support queue — issues resolved in <4 hours guaranteed
            5. 💌 Executive-level acknowledgment for 2+ year customers
            
            **Economics:** Cost of retention offer ($50–$200) vs revenue saved ($1,200/year).
            """)

    # ── SCENARIO 4 ────────────────────────────────────────────────────────────
    with st.expander("🌱 Scenario 4 — New Customers (0–12 months)"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Profile:**  
            Tenure < 12 months. This is where churn is highest.
            New customers haven't yet formed loyalty habits or felt value.
            
            **Root Cause:**  
            Poor onboarding = customer never realises full value.
            Issues in first 90 days predict churn better than almost any other signal.
            """)
        with col2:
            st.markdown("""
            **Onboarding Playbook (Days 1–90):**
            - **Day 1:** Welcome email + "Getting Started" guide
            - **Day 7:** Check-in: "Is everything set up correctly?"
            - **Day 30:** "How is it going?" survey + free service offer
            - **Day 60:** Usage tip email + feature highlight
            - **Day 90:** Loyalty milestone email + contract offer
            
            **If no app login in 7 days:** Trigger "We miss you" reminder.
            """)

    # ── SCENARIO 5 ────────────────────────────────────────────────────────────
    with st.expander("⚡ Scenario 5 — Fiber Optic Customers"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Profile:**  
            Internet service = Fiber optic. Churn rate ~42% (vs 19% for DSL).
            These customers pay more and expect more.
            
            **Why they churn:**  
            Price-value mismatch. They are paying premium prices but 
            often don't see premium service quality.
            Speed issues, reliability complaints, or simply found a 
            cheaper alternative.
            """)
        with col2:
            st.markdown("""
            **Action Steps:**
            1. 🔍 **Proactive speed test** campaign: "We're monitoring your connection quality"
            2. 💰 Offer **bundled value**: add security + backup for same price
            3. 📊 Show **speed comparison**: "You're getting X Mbps vs neighbourhood average Y"
            4. 🤝 For complaints: service credit automatically (don't wait for customer to ask)
            5. 💡 Educate on value: "You're using X GB/month — here's why Fiber pays off"
            """)

    # ── SCENARIO 6 ────────────────────────────────────────────────────────────
    with st.expander("💳 Scenario 6 — Electronic Check Payers"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Profile:**  
            Payment method = Electronic check.
            This group has the highest churn rate of any payment method (~45%).
            
            **Why they churn:**  
            Electronic check users are more "active" in their billing decisions —
            they consciously choose to pay each month rather than set-and-forget.
            This active billing awareness makes them more likely to notice 
            charges and question value.
            """)
        with col2:
            st.markdown("""
            **Action Steps:**
            1. 💸 Offer **$5/month discount** to switch to auto-pay
            2. 📱 Frame as convenience: "Save time every month — never miss a payment"
            3. 📧 Send auto-pay conversion email at renewal time
            4. 🏦 Specifically target bank transfer (more trusted than credit card for some)
            
            **Impact:** Auto-pay customers have 28% lower churn AND lower payment failure rates.
            """)

    # ── SCENARIO 7: LOYAL CUSTOMERS ───────────────────────────────────────────
    with st.expander("🏆 Scenario 7 — Loyal Customers (48+ months) — PROACTIVE"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Profile:**  
            Tenure > 48 months AND low churn probability.
            These customers are your biggest asset. Don't take them for granted.
            
            **Why they churn (eventually):**  
            Complacency — they see ads for competitor deals and wonder 
            "why am I paying more than new customers?"
            Loyalty penalty is the biggest silent churn driver.
            """)
        with col2:
            st.markdown("""
            **Proactive Retention:**
            1. 🎂 **Loyalty anniversary email** at 1, 2, 3, 4, 5 year marks
            2. 🎁 Automatic loyalty rewards: service credit, speed boost, free month
            3. 💰 Match **new customer pricing** proactively (before they ask)
            4. 🌟 "Loyalty status" programme: Gold, Platinum tiers with real perks
            5. 📋 Yearly "account review": show them value they've received this year
            """)

    # ── ESCALATION MATRIX ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### ⚡ Escalation Matrix — Who Acts on What")

    matrix_data = {
        'Churn Risk':   ['<30% (Low)',    '30–60% (Medium)',       '60–80% (High)',           '>80% (Critical)'],
        'Team':         ['Marketing',     'Customer Success',      'Retention Specialist',    'VP / Director Level'],
        'Channel':      ['Email',         'In-app + Email',        'Phone Call',              'Personal Phone + Executive Email'],
        'Timeline':     ['Monthly email', 'Within 1 week',         'Within 48 hours',         'Within 24 hours'],
        'Offer Level':  ['None / Soft',   'Free trial add-on',     'Up to 15% discount',      'Up to 25% discount + VIP treatment'],
    }
    matrix_df = pd.DataFrame(matrix_data)
    st.dataframe(matrix_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: PREDICTION HISTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("#### History of all customer predictions run through this system")

    history = load_prediction_history()

    if history.empty:
        st.info("No predictions recorded yet. Run some predictions on the **🔍 Predict** page first!")
    else:
        # ── KPIs ──────────────────────────────────────────────────────────────
        total_pred  = len(history)
        high_risk   = (history['risk_level'] == 'High').sum()
        avg_prob    = history['churn_probability'].mean() * 100

        h1, h2, h3 = st.columns(3)
        h1.metric("Total Predictions Run", total_pred)
        h2.metric("High Risk Customers", high_risk,
                  delta=f"{high_risk/total_pred*100:.0f}% of total" if total_pred > 0 else None)
        h3.metric("Avg Churn Probability", f"{avg_prob:.1f}%")

        # ── TREND CHART ───────────────────────────────────────────────────────
        st.plotly_chart(plot_history_trend(history), use_container_width=True)

        # ── RISK DISTRIBUTION ─────────────────────────────────────────────────
        col1, col2 = st.columns(2)

        with col1:
            risk_counts = history['risk_level'].value_counts().reset_index()
            risk_counts.columns = ['Risk Level', 'Count']
            fig_risk = px.pie(
                risk_counts, values='Count', names='Risk Level',
                color='Risk Level',
                color_discrete_map={'High': '#ef4444', 'Medium': '#f97316', 'Low': '#22c55e'},
                title='Risk Distribution of Predicted Customers',
                hole=0.4
            )
            fig_risk.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=320)
            st.plotly_chart(fig_risk, use_container_width=True)

        with col2:
            # Contract breakdown
            if 'contract' in history.columns:
                contract_churn = history.groupby('contract')['churn_probability'].mean() * 100
                fig_c = px.bar(
                    x=contract_churn.index, y=contract_churn.values,
                    title='Avg Churn Probability by Contract Type',
                    labels={'x': 'Contract', 'y': 'Avg Churn Prob (%)'},
                    color=contract_churn.values,
                    color_continuous_scale='RdYlGn_r'
                )
                fig_c.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    height=320, coloraxis_showscale=False
                )
                fig_c.update_yaxes(gridcolor='#e5e7eb')
                st.plotly_chart(fig_c, use_container_width=True)

        # ── HISTORY TABLE ─────────────────────────────────────────────────────
        st.markdown("**Full History Log**")
        display_history = history.copy()
        display_history['churn_probability'] = (display_history['churn_probability'] * 100).round(1)
        display_history = display_history.rename(columns={
            'timestamp':         'Time',
            'tenure':            'Tenure',
            'monthly_charges':   'Monthly $',
            'contract':          'Contract',
            'internet':          'Internet',
            'churn_prediction':  'Predicted Churn',
            'churn_probability': 'Probability (%)',
            'risk_level':        'Risk'
        })
        st.dataframe(
            display_history,
            use_container_width=True,
            hide_index=True,
            column_config={
                'Predicted Churn': st.column_config.CheckboxColumn('Churns?'),
                'Probability (%)': st.column_config.ProgressColumn(
                    'Probability (%)', min_value=0, max_value=100, format='%.1f%%'
                )
            }
        )

        # Download history
        csv = history.to_csv(index=False)
        st.download_button(
            "📥 Download History CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        # Clear history
        if st.button("🗑️ Clear History", type="secondary"):
            if os.path.exists('data/prediction_history.csv'):
                os.remove('data/prediction_history.csv')
                st.success("History cleared.")
                st.rerun()