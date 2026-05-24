"""
src/knn_recommender.py
───────────────────────
Logic KNN — quyết định cho mượn sách dựa trên hành vi của
những người dùng tương tự (k láng giềng gần nhất).

Pipeline tổng thể:
  SVM (xác suất trả đúng hạn)
    └─ nếu eligible=True
         └─ KNN (tìm k láng giềng → đếm tỉ lệ trả đúng hạn)
              └─ nếu approve_ratio >= KNN_APPROVE_RATIO → CHO MƯỢN

Tại sao KNN thay vì chỉ dùng SVM?
  - SVM quyết định theo ranh giới tuyến/phi tuyến trên toàn dữ liệu
  - KNN cho câu trả lời "người giống bạn nhất đã làm gì?" → trực quan, giải thích được
  - Kết hợp 2 góc nhìn → quyết định chắc chắn hơn
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.config import (
    KNN_K, KNN_METRIC, KNN_WEIGHTS,
    KNN_APPROVE_RATIO, FEATURE_COLS, TARGET_COL,
    PROCESSED_USERS
)
from src.preprocessor import load_raw_users, encode_nghe_nghiep
from src.svm_classifier import get_scaler


# ─────────────────────────────────────────────────────────────────────────────
# LOAD & FIT KNN  (1 lần khi import)
# ─────────────────────────────────────────────────────────────────────────────
def _load_and_fit() -> tuple:
    """
    Đọc dữ liệu đã xử lý, scale và fit KNN.
    Trả về (knn_model, X_scaled, df_full).
    """
    df      = load_raw_users()
    df      = encode_nghe_nghiep(df)
    scaler  = get_scaler()   # dùng cùng scaler với SVM để nhất quán

    X        = df[FEATURE_COLS].values
    X_scaled = scaler.transform(X)

    knn = NearestNeighbors(
        n_neighbors=KNN_K + 1,   # +1 vì sẽ bỏ chính nó khi cần
        metric=KNN_METRIC,
        algorithm="auto"
    )
    knn.fit(X_scaled)
    return knn, X_scaled, df


_knn_model, _X_scaled, _df = _load_and_fit()


# ─────────────────────────────────────────────────────────────────────────────
# API CHÍNH
# ─────────────────────────────────────────────────────────────────────────────
def decide_loan(user_features: dict) -> dict:
    """
    Tìm K láng giềng gần nhất và quyết định có cho mượn sách không.

    Parameters
    ----------
    user_features : dict theo FEATURE_COLS
        VD: {"Tuoi": 25, "ThuNhap": 6000000, "Thang": 3, "NgheNghiep_encoded": 0}

    Returns
    -------
    dict:
        approved         : bool   — True = cho mượn
        approve_ratio    : float  — tỉ lệ láng giềng trả đúng hạn
        neighbors        : list[dict] — thông tin K láng giềng (để UI hiển thị)
        decision_label   : str    — nhãn quyết định
        reason           : str    — giải thích ngắn
    """
    scaler   = get_scaler()
    row      = pd.DataFrame([user_features])[FEATURE_COLS]
    x_scaled = scaler.transform(row)

    # Tìm K+1 láng giềng (bao gồm chính nó nếu có trong DB)
    distances, indices = _knn_model.kneighbors(x_scaled, n_neighbors=KNN_K + 1)
    distances = distances[0]
    indices   = indices[0]

    # Lọc bỏ láng giềng có distance = 0 (chính xác là người dùng đang xét)
    # rồi lấy K láng giềng đầu tiên
    neighbor_rows = []
    for dist, idx in zip(distances, indices):
        if dist < 1e-8:   # bỏ điểm trùng khít (có thể là chính nó)
            continue
        neighbor_rows.append((dist, idx))
        if len(neighbor_rows) == KNN_K:
            break

    # Nếu không đủ K (dataset quá nhỏ), lấy tất cả
    if not neighbor_rows:
        neighbor_rows = list(zip(distances[:KNN_K], indices[:KNN_K]))

    # Đếm tỉ lệ trả đúng hạn trong nhóm láng giềng
    on_time_count = sum(
        int(_df.iloc[idx][TARGET_COL]) for _, idx in neighbor_rows
    )
    approve_ratio = on_time_count / len(neighbor_rows)
    approved      = approve_ratio >= KNN_APPROVE_RATIO

    # Thông tin láng giềng để hiển thị trong UI
    neighbors_info = []
    for dist, idx in neighbor_rows:
        row_data = _df.iloc[idx]
        neighbors_info.append({
            "HoTen"         : row_data.get("HoTen", f"User_{idx}"),
            "Tuoi"          : int(row_data["Tuoi"]),
            "NgheNghiep"    : row_data.get("NgheNghiep", "—"),
            "ThuNhap"       : int(row_data["ThuNhap"]),
            "TraDungHan"    : "✅ Đúng hạn" if int(row_data[TARGET_COL]) == 1 else "❌ Trễ hạn",
            "KhoangCach"    : round(float(dist), 4),
        })

    if approved:
        decision_label = "✅ ĐỒNG Ý CHO MƯỢN"
        reason = (
            f"{on_time_count}/{len(neighbor_rows)} người dùng tương tự "
            f"đã trả sách đúng hạn ({approve_ratio:.0%})"
        )
    else:
        decision_label = "❌ TỪ CHỐI CHO MƯỢN"
        reason = (
            f"Chỉ {on_time_count}/{len(neighbor_rows)} người dùng tương tự "
            f"trả đúng hạn ({approve_ratio:.0%}) — dưới ngưỡng {KNN_APPROVE_RATIO:.0%}"
        )

    return {
        "approved"      : approved,
        "approve_ratio" : round(approve_ratio, 4),
        "on_time_count" : on_time_count,
        "total_neighbors": len(neighbor_rows),
        "neighbors"     : neighbors_info,
        "decision_label": decision_label,
        "reason"        : reason,
    }