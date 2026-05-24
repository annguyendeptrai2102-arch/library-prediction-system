"""
src/preprocessor.py
────────────────────
Xử lý & làm sạch dữ liệu thô → dữ liệu sẵn sàng cho model.

Các bước:
  1. Đọc CSV thô
  2. Label Encode cột NgheNghiep → NgheNghiep_encoded
  3. StandardScaler cho Tuoi, ThuNhap (cần thiết cho cả SVM lẫn KNN)
     - ThuNhap có giá trị ~10–26 triệu, Tuoi chỉ ~18–56
       → nếu không scale, KNN bị dominated bởi ThuNhap
  4. Lưu file đã xử lý vào data/processed/
  5. Trả về (X_scaled, y, scaler) để dùng khi predict online
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.config import (
    RAW_USERS, PROCESSED_USERS, PROCESSED_BOOKS,
    RAW_BOOKS, NGHE_NGHIEP_MAP, FEATURE_COLS, TARGET_COL
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. ĐỌC & CHUẨN HOÁ
# ─────────────────────────────────────────────────────────────────────────────
def load_raw_users(path: str = RAW_USERS) -> pd.DataFrame:
    """
    Đọc file users_data.csv thô.
    Tự động fillna và strip khoảng trắng để tránh lỗi encode.
    """
    df = pd.read_csv(path, encoding="utf-8")

    # Xoá khoảng trắng cột phân loại
    if "NgheNghiep" in df.columns:
        df["NgheNghiep"] = df["NgheNghiep"].fillna("").astype(str).str.strip()

    # Ép kiểu số
    for col in ["Tuoi", "ThuNhap", "Thang"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0).astype(int)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. LABEL ENCODING NGHỀ NGHIỆP
# ─────────────────────────────────────────────────────────────────────────────
def encode_nghe_nghiep(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map NgheNghiep → NgheNghiep_encoded theo NGHE_NGHIEP_MAP trong config.
    Dùng mapping thủ công thay LabelEncoder để đảm bảo nhất quán
    giữa lúc train và lúc predict online.
    Giá trị không có trong map → mã -1 (unknown).
    """
    df = df.copy()
    df["NgheNghiep_encoded"] = df["NgheNghiep"].map(NGHE_NGHIEP_MAP).fillna(-1).astype(int)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE SCALING  — StandardScaler
#
#   Tại sao StandardScaler thay vì MinMaxScaler?
#   - SVM với kernel RBF nhạy với outlier → StandardScaler ổn định hơn
#   - KNN dùng Euclidean distance → cũng cần scale đều các chiều
#   - MinMaxScaler đẩy outlier về 0 hoặc 1, biến dạng phân phối
# ─────────────────────────────────────────────────────────────────────────────
def fit_scaler(X: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """
    Fit StandardScaler trên tập train, trả về (X_scaled, scaler).
    Scaler cần được lưu lại để transform dữ liệu mới khi predict.
    """
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def transform_single(user_dict: dict, scaler: StandardScaler) -> np.ndarray:
    """
    Transform 1 người dùng mới (dict) → vector đã scale.
    Dùng khi predict online từ form nhập liệu.

    Parameters
    ----------
    user_dict : {"Tuoi": 25, "ThuNhap": 6000000, "Thang": 3, "NgheNghiep_encoded": 0}
    scaler    : StandardScaler đã fit trên tập train
    """
    row = pd.DataFrame([user_dict])[FEATURE_COLS]
    return scaler.transform(row)


# ─────────────────────────────────────────────────────────────────────────────
# 4. PIPELINE ĐẦY ĐỦ: raw → processed
# ─────────────────────────────────────────────────────────────────────────────
def run_preprocessing(save: bool = True) -> tuple:
    """
    Chạy toàn bộ pipeline tiền xử lý:
      raw CSV → encode → scale → lưu processed CSV

    Returns
    -------
    X_scaled : np.ndarray  — feature matrix đã scale
    y        : pd.Series   — target (0/1)
    scaler   : StandardScaler đã fit
    df       : DataFrame đã encode (chưa scale) — để lưu CSV
    """
    # Đọc & encode
    df = load_raw_users()
    df = encode_nghe_nghiep(df)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Scale
    X_scaled, scaler = fit_scaler(X)

    # Lưu processed CSV
    if save:
        os.makedirs(os.path.dirname(PROCESSED_USERS), exist_ok=True)
        df_out = df.copy()
        scaled_df = pd.DataFrame(X_scaled, columns=[f"{c}_scaled" for c in FEATURE_COLS])
        df_out = pd.concat([df_out, scaled_df], axis=1)
        df_out.to_csv(PROCESSED_USERS, index=False, encoding="utf-8")

        # Books chỉ copy sang processed (không cần scale)
        books_df = pd.read_csv(RAW_BOOKS, encoding="utf-8")
        books_df.to_csv(PROCESSED_BOOKS, index=False, encoding="utf-8")

        print(f"[Preprocessor] Đã lưu: {PROCESSED_USERS}")
        print(f"[Preprocessor] Đã lưu: {PROCESSED_BOOKS}")

    return X_scaled, y, scaler, df