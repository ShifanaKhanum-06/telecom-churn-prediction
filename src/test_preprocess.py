"""
Basic smoke tests for src/preprocess.py.
Run with: pytest src/test_preprocess.py -v  (from the project root)
"""
import os
import sys

sys.path.append(os.path.dirname(__file__))
from preprocess import load_and_preprocess

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


def test_load_and_preprocess_shapes():
    X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess(
        DATA_PATH
    )

    # Same number of features across train/test/scaler/feature_names
    assert X_train.shape[1] == X_test.shape[1] == len(feature_names)

    # Roughly an 80/20 split
    total = X_train.shape[0] + X_test.shape[0]
    assert abs(X_test.shape[0] / total - 0.2) < 0.02

    # Labels are binary
    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})


def test_no_missing_values():
    X_train, X_test, *_ = load_and_preprocess(DATA_PATH)
    import numpy as np

    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()


if __name__ == "__main__":
    test_load_and_preprocess_shapes()
    test_no_missing_values()
    print("✅ All smoke tests passed.")
