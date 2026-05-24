"""
src/utils.py
─────────────
Hàm hỗ trợ dùng chung cho toàn project.
"""

import pandas as pd
from src.config import NGHE_NGHIEP_MAP, NGHE_NGHIEP_INV, RAW_BOOKS


def nghe_nghiep_to_code(nghe_nghiep: str) -> int:
    """Chuyển tên nghề nghiệp → mã số. Trả -1 nếu không tìm thấy."""
    return NGHE_NGHIEP_MAP.get(nghe_nghiep.strip(), -1)


def code_to_nghe_nghiep(code: int) -> str:
    """Chuyển mã số → tên nghề nghiệp."""
    return NGHE_NGHIEP_INV.get(code, "Không xác định")


def format_currency(value: int) -> str:
    """Format số tiền VND có dấu phẩy. VD: 6000000 → '6,000,000 VNĐ'"""
    return f"{value:,.0f} VNĐ"


def load_books() -> pd.DataFrame:
    """Đọc danh sách sách để hiển thị trong UI."""
    try:
        return pd.read_csv(RAW_BOOKS, encoding="utf-8")
    except Exception:
        return pd.DataFrame()


def build_user_features(tuoi: int, thu_nhap: int,
                        thang: int, nghe_nghiep: str) -> dict:
    """
    Tạo dict feature từ input người dùng.
    Đây là hàm cầu nối giữa form nhập liệu và engine dự đoán.
    """
    return {
        "Tuoi"               : tuoi,
        "ThuNhap"            : thu_nhap,
        "Thang"              : thang,
        "NgheNghiep_encoded" : nghe_nghiep_to_code(nghe_nghiep),
    }