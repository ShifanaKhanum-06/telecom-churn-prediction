import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(filepath):

    # ── LOAD DATA ─────────────────────────────
    df = pd.read_csv(filepath)

    # ── DROP ID COLUMN ───────────────────────
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    # ── FIX TotalCharges (IMPORTANT) ─────────
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # ── ENCODE TARGET ────────────────────────
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # ── ONE-HOT ENCODING ─────────────────────
    df = pd.get_dummies(df)

    # ── FINAL SAFETY CHECK (REMOVE ANY NaN) ──
    df = df.dropna()

    # ── SPLIT FEATURES & TARGET ──────────────
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    feature_names = X.columns.tolist()

    # ── TRAIN TEST SPLIT ─────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── SCALING ──────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, feature_names