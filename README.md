# 📡 AI-Powered Telecom Customer Churn Prediction & Retention Intelligence System

An end-to-end machine learning system that predicts telecom customer churn risk, explains *why* each customer is at risk using SHAP, segments the customer base, and generates a business retention playbook — served through a multi-page Streamlit dashboard and a FastAPI inference service.

## Why this project

Telecom operators lose 15–25% of subscribers annually to churn, and acquiring a new customer costs 5–7x more than retaining one. This project turns a raw customer dataset into an actionable, explainable retention tool rather than a black-box accuracy number.

## Features

- **XGBoost churn classifier** trained on the IBM Telco Customer Churn dataset, with SMOTE to correct class imbalance
- **SHAP explainability** — every prediction comes with the top features driving that specific customer's risk score
- **Customer segmentation** view for grouping the base by risk and value
- **Retention playbook engine** that maps risk segments to recommended interventions
- **Analytics dashboard** for portfolio-level churn KPIs
- **FastAPI inference service** (`/predict`) with Pydantic-validated input and OpenAPI docs at `/docs`
- **Streamlit multi-page app** as the primary user-facing interface

## Architecture

```
                 ┌────────────────────┐
                 │   Raw Telco CSV     │
                 └─────────┬───────────┘
                            │
                 ┌─────────▼───────────┐
                 │  src/preprocess.py   │  cleaning, encoding, scaling
                 └─────────┬───────────┘
                            │
                 ┌─────────▼───────────┐
                 │    src/train.py      │  SMOTE + XGBoost + SHAP explainer
                 └─────────┬───────────┘
                            │
                 ┌─────────▼───────────┐
                 │   models/*.pkl        │  model, scaler, feature_names, explainer
                 └─────────┬───────────┘
                    ┌───────┴────────┐
          ┌─────────▼──────┐  ┌──────▼─────────┐
          │  app/api.py     │  │  app/Home.py    │
          │  FastAPI service │  │  Streamlit app  │
          └─────────────────┘  └────────┬────────┘
                                          │
                          ┌───────────────┼────────────────┐
                    Predict.py     Dashboard.py    Segmentation.py / Playbook.py
```

## Project structure

```
telecom-churn-prediction/
├── app/
│   ├── Home.py              # Streamlit entry point
│   ├── api.py                # FastAPI inference service
│   ├── styles.py              # shared CSS theme
│   └── pages/
│       ├── Predict.py
│       ├── Dashboard.py
│       ├── Segmentation.py
│       └── Playbook.py
├── src/
│   ├── preprocess.py         # data cleaning + feature prep
│   ├── train.py                # model training + SHAP explainer export
│   ├── analytics.py           # dashboard-layer analytics
│   ├── playbook.py             # retention recommendation logic
│   └── test_preprocess.py     # smoke tests
├── data/                        # dataset (not tracked if large — see .gitignore)
├── models/                      # trained artifacts: model, scaler, feature list, explainer
├── notebooks/01_EDA.ipynb     # exploratory data analysis
├── download_data.py            # fetches the source dataset
├── requirements.txt
└── README.md
```

## Getting started

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd telecom-churn-prediction

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Get the dataset
python download_data.py

# 5. Train the model (saves model/scaler/SHAP explainer to models/)
python src/train.py

# 6. Run the Streamlit app
streamlit run app/Home.py

# 7. (Optional) Run the FastAPI service
uvicorn app.api:app --reload --app-dir .
# Interactive docs: http://127.0.0.1:8000/docs
```

## Model performance

> Run `python src/train.py` and paste your actual accuracy / precision / recall / F1 / ROC-AUC here after training. Numbers should always come from your own latest run, not be hardcoded in the README.

## Tech stack

Python · pandas · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · SHAP · Streamlit · FastAPI · Plotly

## Roadmap / future scope

- [ ] Hyperparameter tuning via `GridSearchCV` / `Optuna` instead of fixed parameters
- [ ] Cross-validation and ROC-AUC / precision-recall curves in the evaluation report
- [ ] Docker container for one-command deployment
- [ ] CI pipeline (GitHub Actions) running `pytest` on every push
- [ ] Model registry / experiment tracking (MLflow)

## License

MIT — see [LICENSE](LICENSE).
