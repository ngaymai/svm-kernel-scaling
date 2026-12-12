"""Lấy tập con train theo (n, seed): stratified và lồng nhau.

Tính chất bảo đảm (playbook §2):
1. **Lồng nhau:** cùng ``seed``, nếu ``n1 < n2`` thì tập con cỡ ``n1`` nằm trọn trong
   tập con cỡ ``n2``.
   Nhờ vậy khi tăng n, chênh lệch kết quả đến từ việc có thêm dữ liệu, không phải từ việc
   lấy một mẫu ngẫu nhiên khác.
2. **Stratified:** tỉ lệ các lớp trong tập con xấp xỉ tỉ lệ trong pool (sai lệch dưới 1 mẫu mỗi lớp
   khi làm tròn).
3. **Tất định:** cùng ``(y_pool, n, seed)`` thì cùng kết quả trên mọi máy.

Cách làm: mỗi lớp xáo trộn riêng; mẫu đứng thứ r trong lớp c (lớp có m_c mẫu) được gán
"vị trí tương đối" (r + u) / m_c với u ~ U(0, 1). Sắp toàn bộ pool theo vị trí tương đối rồi lấy
n phần tử đầu. Mọi tiền tố của thứ tự này đều gần đúng tỉ lệ lớp, và tiền tố ngắn luôn nằm trong
tiền tố dài, nên cả ba tính chất cùng đúng.
"""

from __future__ import annotations

import numpy as np


def stratified_order(y_pool: np.ndarray, seed: int) -> np.ndarray:
    """Thứ tự (hoán vị chỉ số của pool) mà mọi tiền tố đều xấp xỉ stratified."""
    y_pool = np.asarray(y_pool)
    rng = np.random.default_rng(seed)
    position = np.empty(len(y_pool), dtype=np.float64)
    for c in np.unique(y_pool):
        idx = np.flatnonzero(y_pool == c)
        perm = rng.permutation(idx)
        m = len(perm)
        position[perm] = (np.arange(m) + rng.random(m)) / m
    # stable sort: tie (rất hiếm) được phá theo chỉ số, vẫn tất định
    return np.argsort(position, kind="stable")


def nested_subsample(y_pool: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Chỉ số (đã sắp tăng dần) của tập con cỡ ``n`` trong pool.

    ``n=None`` nghĩa là lấy toàn bộ pool.
    """
    size = len(y_pool)
    if n is None:
        return np.arange(size)
    if not 1 <= n <= size:
        raise ValueError(f"n phải trong [1, {size}] (cỡ pool), nhận {n}")
    order = stratified_order(y_pool, seed)
    return np.sort(order[:n])
