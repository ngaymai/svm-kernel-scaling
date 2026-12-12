"""<Tên mô hình> (<tác giả, năm>): <một dòng mô tả>.

Mẫu class tự cài đặt. Copy thành ``src/svmscale/models/<tên>.py``, đổi tên class, điền phần TODO.
Hợp đồng (runner kiểm tra trước khi chạy): docs/integration_guide.md, kịch bản C.

- Bước biến đổi đặc trưng: giữ ``TransformerMixin`` và ``transform``; xóa ``predict``.
- Bước phân loại cuối pipeline: đổi sang ``ClassifierMixin``, giữ ``predict``; xóa ``transform``.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MyFeatureMap(BaseEstimator, TransformerMixin):
    # (1) Mọi tham số khai ở __init__, có mặc định, và CHỈ gán nguyên tên, không xử lý gì thêm.
    # (2) Có ngẫu nhiên thì phải có tham số tên đúng là `random_state`; runner tự gán theo seed.
    def __init__(self, gamma=1.0, n_components=1000, random_state=None):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    # (3) fit(X, y) trả về self. Thuộc tính học được có hậu tố `_`.
    def fit(self, X, y=None):
        rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]
        # TODO: học tham số từ X, ví dụ self.W_ = rng.normal(...).astype(np.float32)
        _ = rng
        return self

    # (4) Trả về float32 để tiết kiệm bộ nhớ (ma trận n × n_components).
    def transform(self, X):
        # TODO: biến đổi X bằng các thuộc tính đã học
        raise NotImplementedError

    # def predict(self, X):  # chỉ khi là bước cuối (ClassifierMixin)
    #     ...
