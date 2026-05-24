# src/knn_core.py
import numpy as np

def find_neighbors(input_vec, data, k=20):
    """
    Hàm dùng chung để tính khoảng cách Euclid 
    và tìm ra K hàng xóm gần nhất.
    """
    # Tính khoảng cách Euclid từ input_vec đến tất cả các hàng trong data
    distances = np.sqrt(np.sum((data - input_vec)**2, axis=1))
    
    # Lấy chỉ số (index) của K hàng xóm gần nhất
    neighbor_indices = np.argsort(distances)[:k]
    return neighbor_indices