from preprocess import load_and_preprocess
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib
import os
import json
import shap

# ── LOAD DATA ─────────────────────────────
path = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
X_train, X_test, y_train, y_test, scaler, features = load_and_preprocess(path)

# ── APPLY SMOTE ───────────────────────────
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# ── TRAIN MODEL ───────────────────────────
model = XGBClassifier(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train_sm, y_train_sm)

# ── PREDICTIONS ───────────────────────────
y_pred = model.predict(X_test)

# ── EVALUATION ────────────────────────────
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))

# ── CREATE MODELS FOLDER IF NOT EXISTS ────
os.makedirs("models", exist_ok=True)

# ── SAVE FILES (CORRECT FORMAT) ───────────
joblib.dump(model, "models/xgboost_best.pkl")     # ✅ correct name
joblib.dump(scaler, "models/scaler.pkl")          # ✅ required for app

# Save feature names properly as JSON
with open("models/feature_names.json", "w") as f:
    json.dump(features, f)

print("\n✅ Model, scaler, and features saved!")

# ── SHAP EXPLAINER ────────────────────────
print("\nCreating SHAP explainer...")

explainer = shap.Explainer(model, X_train_sm)

joblib.dump(explainer, "models/shap_explainer.pkl")

print("✅ SHAP explainer saved!")