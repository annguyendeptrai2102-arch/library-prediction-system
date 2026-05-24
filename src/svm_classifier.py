"""
src/svm_classifier.py
──────────────────────
Load SVM model từ joblib và cung cấp hàm predict cho pipeline.
"""
import os
import joblib
import numpy as np
import pandas as pd

from src import svm_params as P
from src.config import FEATURE_COLS, SVM_PROBA_THRESHOLD

_BASE = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH  = os.path.join(_BASE, "svm_model.joblib")
_SCALER_PATH = os.path.join(_BASE, "scaler.joblib")

# Load model + scaler (1 lần khi import)
try:
    _svm    = joblib.load(_MODEL_PATH)
    _scaler = joblib.load(_SCALER_PATH)
except FileNotFoundError:
    raise FileNotFoundError(
        "Chưa có model! Hãy chạy: python train_script.py"
    )


def predict_return_probability(user_features: dict) -> dict:
    """
    Dự đoán xác suất người dùng trả sách đúng hạn.

    Parameters
    ----------
    user_features : {"Tuoi": 25, "ThuNhap": 6000000, "Thang": 3, "NgheNghiep_encoded": 0}

    Returns
    -------
    dict: proba_on_time, proba_late, prediction, eligible, label
    """
    row      = pd.DataFrame([user_features])[FEATURE_COLS]
    x_scaled = _scaler.transform(row)

    proba      = _svm.predict_proba(x_scaled)[0]
    proba_on   = float(proba[1])
    prediction = int(_svm.predict(x_scaled)[0])
    eligible   = proba_on >= SVM_PROBA_THRESHOLD
    label      = "Trả đúng hạn ✅" if prediction == 1 else "Có thể trễ hạn ⚠️"

    return {
        "proba_on_time": round(proba_on, 4),
        "proba_late"   : round(float(proba[0]), 4),
        "prediction"   : prediction,
        "eligible"     : eligible,
        "label"        : label,
    }


def get_metrics() -> dict:
    return P.METRICS


def get_scaler():
    return _scaler