"""
src/config.py
─────────────
Lưu toàn bộ tham số hằng số, mapping, và đường dẫn file.
Thay đổi ở đây sẽ ảnh hưởng toàn bộ pipeline — không cần sửa từng file.
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# ĐƯỜNG DẪN FILE
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_USERS      = os.path.join(BASE_DIR, "data", "raw",       "users_data.csv")
RAW_BOOKS      = os.path.join(BASE_DIR, "data", "raw",       "books_data.csv")
PROCESSED_USERS = os.path.join(BASE_DIR, "data", "processed", "users_encoded.csv")
PROCESSED_BOOKS = os.path.join(BASE_DIR, "data", "processed", "books_ready.csv")

SVM_PARAMS_PATH = os.path.join(BASE_DIR, "src", "svm_params.py")   # tham số lưu dạng code

# ─────────────────────────────────────────────────────────────────────────────
# THAM SỐ MÔ HÌNH
# ─────────────────────────────────────────────────────────────────────────────

# KNN — quyết định cho mượn
KNN_K             = 15          # số láng giềng gần nhất
KNN_METRIC        = "euclidean"
KNN_WEIGHTS       = "uniform"

# SVM — dự đoán khả năng trả sách
SVM_KERNEL        = "rbf"      # 'rbf' hoặc 'linear'
SVM_C             = 10.0        # tham số regularization
SVM_GAMMA         = "scale"    # 'scale' | 'auto' | float
SVM_TEST_SIZE     = 0.2        # tỉ lệ test (80/20)
SVM_RANDOM_STATE  = 42

# ─────────────────────────────────────────────────────────────────────────────
# MAPPING NGHỀ NGHIỆP → SỐ  (Label Encoding thủ công — nhất quán giữa train/predict)
# ─────────────────────────────────────────────────────────────────────────────
NGHE_NGHIEP_MAP = {
    "Sinh vien"          : 0,
    "Giao vien"          : 1,
    "Ky su"              : 2,
    "Bac si"             : 3,
    "Ke toan"            : 4,
    "Lap trinh vien"     : 5,
    "Quan ly"            : 6,
    "Giam doc"           : 7,
    "Y ta"               : 8,
    "Nhan vien van phong": 9,
}
NGHE_NGHIEP_INV = {v: k for k, v in NGHE_NGHIEP_MAP.items()}  # inverse map

# ─────────────────────────────────────────────────────────────────────────────
# CỘT ĐẶC TRƯNG
# ─────────────────────────────────────────────────────────────────────────────
# Cột dùng để train SVM & KNN (sau khi encode)
FEATURE_COLS = ["Tuoi", "ThuNhap", "Thang", "NgheNghiep_encoded"]
TARGET_COL   = "DaTraSachDungHan"

# ─────────────────────────────────────────────────────────────────────────────
# NGƯỠNG QUYẾT ĐỊNH CHO MƯỢN
# ─────────────────────────────────────────────────────────────────────────────
# Nếu SVM_PROBA_THRESHOLD tỉ lệ "trả đúng hạn" đủ cao → KNN mới được chạy
SVM_PROBA_THRESHOLD = 0.55   # xác suất tối thiểu để được xét cho mượn
KNN_APPROVE_RATIO   = 0.6    # ≥ 60% láng giềng trả đúng hạn → cho mượn