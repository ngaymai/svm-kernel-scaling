# Hướng dẫn tích hợp: thêm mô hình, chạy thí nghiệm, lấy kết quả

> Dành cho mọi thành viên. Mục tiêu: **đọc tài liệu này là tự làm được, không phải sửa runner và không phải hỏi người viết runner.**
> Nếu bạn phải hỏi ai đó mới làm tiếp được, đó là lỗi của tài liệu: ghi câu hỏi vào mục 8 "Lỗi thường gặp" (hoặc mở Issue) để sửa.
>
> Kiến trúc code: [`architecture.md`](architecture.md).
>
> Trạng thái: **bản nháp thiết kế.** Code chưa viết; khi code xong (block B2), mọi lệnh ở đây sẽ được chạy thử nguyên văn và cập nhật.

## 0. Đọc mục nào

| Bạn muốn | Đọc |
|---|---|
| Chạy thử lần đầu | 1, 2 |
| Thêm hoặc tune một mô hình (Long) | 1, 3, 4 (kịch bản B, C), 6, 8 |
| Train trên Colab GPU rồi đưa kết quả về (Long) | 4 (kịch bản D) |
| Lấy bảng, hình, số liệu cho báo cáo; review code (Mạnh) | 1, 5, 6 |
| Tra file nào làm gì | 7 |

---

## 1. Bức tranh trong 1 phút

```
configs/dataset/<ds>.yaml        configs/preprocess/<p>.yaml       configs/model/<m>.yaml
   (split cố định, γ chung)         (vd: StandardScaler)              (các bước của mô hình)
            │                               │                                 │
            ▼                               └──────────────┬──────────────────┘
  lấy tập con n mẫu (seed) ──────────────►  Pipeline = preprocess.steps + model.steps
                                                           │
                       configs/protocol/<p>.yaml ──► lưới n, seed, timeout, số worker
                                                           │
                                     fit trong subprocess riêng (đo thời gian, bộ nhớ, có timeout)
                                                           │
                                       dự đoán trên test ──► 1 dòng CSV ──► plots / stats / report
```

Ba điều cần nhớ:
1. **Một lệnh cho mọi việc:** `python -m svmscale.run <các lựa chọn>`.
2. **Runner tự ghép bước tiền xử lý trước mô hình.** Đừng thêm `StandardScaler` vào mô hình của bạn.
3. **Mọi mô hình kernel dùng chung một γ** lấy từ `configs/dataset/<ds>.yaml` (viết `${dataset.gamma}`).

---

## 2. Cài đặt lần đầu (khoảng 10 phút)

```powershell
git clone <url-repo-của-nhóm>
```
```powershell
cd <thư-mục-repo>; python -m venv .venv; .venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt; pip install -e .[dev]
```
```powershell
pre-commit install
```
```powershell
Copy-Item configs/local/example.yaml configs/local/default.yaml
```
Sửa `configs/local/default.yaml`: tên máy (`host_label`) và số job song song (`n_workers`) hợp với máy của bạn. File này không commit.
```powershell
python -m svmscale.data.prepare
```
```powershell
python -m svmscale.run model=logreg dataset=covtype protocol=quick
```

Lệnh cuối chạy trong khoảng một phút và in ra tóm tắt. Thấy dòng `ok` là môi trường đã đúng.
Trên Linux hoặc Colab, thay dòng kích hoạt venv bằng `source .venv/bin/activate` (Colab không cần venv).

---

## 3. Hydra trong 5 phút: chỉ cần 4 thứ

Repo dùng [Hydra](https://hydra.cc) để quản lý config. Bạn chỉ cần biết:

| # | Muốn | Cú pháp | Ví dụ |
|---|---|---|---|
| 1 | Chọn một file trong nhóm config | `<nhóm>=<tên file>` | `model=rff_svm dataset=fashion_mnist protocol=quick` |
| 2 | Đổi một giá trị | `<đường.dẫn>=<giá trị>` | `model.hparams.C=8` |
| 3 | Chạy nhiều tổ hợp | thêm `-m`, các giá trị cách nhau bằng dấu phẩy | `-m "model.hparams.C=1,4,16"` |
| 4 | Dùng tổ hợp đã gom sẵn | `experiment=<tên>` | `experiment=covtype_rbf_svm` |

**Quy tắc gõ trên PowerShell:** giá trị có dấu phẩy, ngoặc vuông, ngoặc tròn hoặc `$` thì **bọc cả cụm trong ngoặc kép**:
```powershell
python -m svmscale.run -m "experiment=glob(covtype_*)" "protocol.seeds=[0,1,2]"
```

**Xem trước sẽ chạy những job nào** (n, seed, đã chạy hay chưa), không chạy gì:
```powershell
python -m svmscale.run experiment=covtype_rbf_svm dry_run=true
```

**Xem config cuối cùng mà không chạy gì** (rất hữu ích khi không chắc giá trị nào đang được dùng):
```powershell
python -m svmscale.run experiment=covtype_rbf_svm --cfg job
```

---

## 4. Kịch bản cho người thêm mô hình

### Kịch bản A: chạy một mô hình có sẵn, chưa tune

Không tạo file nào.
```powershell
python -m svmscale.run model=nystroem_svm dataset=covtype
```
Kết quả có `params_status=default` nên **không lên biểu đồ báo cáo** (xem 5.3).

### Kịch bản B: đã tune xong, muốn ghi tham số chính thức

1. Copy `templates/experiment.yaml` (dòng đầu `# @package _global_` giữ nguyên) thành `configs/experiment/<dataset>_<model>.yaml`, ví dụ `covtype_rff_svm.yaml`.
2. Sửa theo mẫu:
   ```yaml
   # @package _global_
   # configs/experiment/covtype_rff_svm.yaml  (dòng @package phải là dòng ĐẦU TIÊN, Hydra cần nó)
   defaults:
     - override /dataset: covtype       # dataset
     - override /model: rff_svm         # tên file trong configs/model/
   model:
     params_status: tuned               # BẮT BUỘC đổi thành tuned, nếu không sẽ bị ẩn khỏi biểu đồ
     hparams:                           # chỉ ghi những tham số đã tune; tên phải có trong hparams của model config
       C: 8.0
       n_components: 2000
   ```
3. Chạy thử nhanh rồi chạy thật:
   ```powershell
   python -m svmscale.run experiment=covtype_rff_svm protocol=quick
   ```
   ```powershell
   python -m svmscale.run experiment=covtype_rff_svm
   ```
4. Mở PR (mục 6).

Quy tắc tune (playbook §4): tune trên tập val, n_tune = 10k, cùng ngân sách số cấu hình với các mô hình khác; ghi không gian tìm kiếm vào khóa `search_space` của model config để báo cáo tự lấy.

**Cách tune** (quét lưới trên tập val bằng `protocol=tuning`, rồi xem bảng chọn):
```powershell
python -m svmscale.run -m model=rff_svm dataset=covtype protocol=tuning "model.hparams.C=0.5,2,8,32" "model.hparams.n_components=1000,2000,4000"
```
```powershell
python -m svmscale.analysis.tuning --dataset covtype
```
Lệnh thứ hai in cấu hình tốt nhất của mỗi mô hình (accuracy trên val; bằng nhau thì lấy cấu hình fit nhanh hơn), ghi `tables/tuning/<ds>/best.csv` và heatmap vào `figures/tuning/<ds>/`. Nếu cảnh báo **điểm tốt nhất nằm ở mép lưới**, mở rộng lưới theo hướng đó rồi quét thêm (job đã chạy được bỏ qua). γ dùng chung của dataset do người phụ trách thí nghiệm scaling chốt; không tự quét `dataset.gamma` cho riêng một mô hình.

### Kịch bản C: mô hình tự cài đặt

**Bước 1. Viết class** trong `src/svmscale/models/<tên>.py`. Copy từ `templates/model_class.py`:

```python
# src/svmscale/models/random_features.py
"""Random Fourier Features (Rahimi & Recht, 2007) cho kernel RBF.

Công thức: z(x) = sqrt(2/D) * cos(W^T x + b), W ~ N(0, 2γ I), b ~ U[0, 2π].
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class RandomFourierFeatures(BaseEstimator, TransformerMixin):
    # (1) Mọi tham số khai ở __init__, có giá trị mặc định, và CHỈ gán nguyên tên, không xử lý gì thêm.
    # (2) Có ngẫu nhiên thì phải có tham số tên đúng là `random_state`; runner tự gán theo seed.
    def __init__(self, gamma=1.0, n_components=1000, random_state=None):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    # (3) Bước giữa pipeline: fit(X, y) trả về self, và transform(X).
    #     Bước cuối pipeline: fit(X, y) trả về self, và predict(X).
    def fit(self, X, y=None):
        rng = np.random.default_rng(self.random_state)
        d = X.shape[1]
        self.W_ = rng.normal(0.0, np.sqrt(2 * self.gamma), size=(d, self.n_components)).astype(
            np.float32
        )
        self.b_ = rng.uniform(0.0, 2 * np.pi, size=self.n_components).astype(np.float32)
        return self

    def transform(self, X):
        return np.sqrt(2.0 / self.n_components) * np.cos(X @ self.W_ + self.b_)
```

Hợp đồng của class (runner kiểm tra trước khi chạy và báo lỗi nếu sai):

| Bắt buộc | Vì sao |
|---|---|
| Kế thừa `BaseEstimator` (và `TransformerMixin` nếu là bước biến đổi, `ClassifierMixin` nếu là bước cuối) | Runner đọc danh sách tham số để kiểm tra config và gán `random_state` |
| Tham số khai trong `__init__`, gán nguyên tên | Quy ước của scikit-learn; sai thì `clone` và kiểm tra tham số hỏng |
| Tham số ngẫu nhiên tên là `random_state` | Đặt tên khác (vd `seed`) thì runner không gán, mọi seed cho cùng kết quả. Runner sẽ cảnh báo |
| Không tự scale dữ liệu bên trong | Runner đã ghép bước tiền xử lý ở trước |
| Thuộc tính học được có hậu tố `_` (`W_`, `b_`) | Quy ước sklearn, giúp phân biệt tham số với trạng thái đã học |

Mô hình viết bằng PyTorch cũng theo đúng hợp đồng này: bọc vòng lặp train trong `fit`, dự đoán trong `predict`.

**Bước 2. Viết model config** `configs/model/<tên>.yaml`. Copy từ `templates/model_config.yaml`:

```yaml
# configs/model/rff_custom.yaml
name: rff_custom                 # DUY NHẤT trong configs/model/; là tên file CSV và nhãn trên biểu đồ
params_status: default           # để default; file experiment (kịch bản B) đổi thành tuned
hparams:                         # các tham số sẽ tune; các bước bên dưới tham chiếu tới đây
  C: 1.0
  n_components: 1000
search_space:                    # không gian tìm kiếm, để báo cáo tự lấy
  C: "2^[-5:15:2]"
  n_components: [500, 1000, 2000, 4000]
steps:                           # KHÔNG thêm StandardScaler ở đây
  - _target_: svmscale.models.random_features.RandomFourierFeatures   # <thư mục>.<file>.<Class>
    gamma: ${dataset.gamma}      # γ chung của dataset, không tự đặt
    n_components: ${model.hparams.n_components}
  - _target_: sklearn.svm.LinearSVC
    C: ${model.hparams.C}
    dual: auto
```

**Bước 3. Kiểm tra rồi chạy:**
```powershell
python -m svmscale.run model=rff_custom dataset=covtype --cfg job
```
```powershell
pytest tests/unit/test_configs.py
```
```powershell
python -m svmscale.run model=rff_custom dataset=covtype protocol=quick
```

**Bước 4.** Tune xong thì làm tiếp kịch bản B với `override /model: rff_custom`. Mở PR.

**Sửa code class rồi chạy lại:** runner tự nhận ra file trong `src/svmscale/models/` đã đổi và chạy lại. Muốn ép chạy lại vì lý do khác: thêm `rerun=true`.

**Lưu ý bộ nhớ:** biến đổi đặc trưng tạo ma trận n × D. Ở n = 500k, D = 4000, float32 là khoảng 8 GB mỗi job. Trả về `float32` và xem playbook §5.4 trước khi chạy D lớn.

### Kịch bản D: train trên máy khác (Colab GPU), đánh giá trên máy chính

> **Chưa có (giai đoạn 2):** `protocol=export` và `protocol=evaluate` chưa được dựng; mục này là thiết kế. Báo người phụ trách runner khi cần.

Dùng khi mô hình quá nặng cho CPU của máy chính. Bạn **không viết code train riêng**: chạy đúng runner của repo với `protocol=export`.

**Trên Colab:**
```python
!git clone <url-repo-của-nhóm> repo
%cd repo
!pip install -q -r requirements.txt && pip install -q -e .
!python -m svmscale.data.prepare --dataset fashion_mnist
!python -m svmscale.run experiment=fmnist_mlp_torch protocol=export
```
Runner train với đúng split, đúng tiền xử lý và tham số như mọi nơi khác, rồi ghi:
- `checkpoints/fashion_mnist/mlp_torch/seed0.joblib` … (mô hình, **không commit**)
- `checkpoints_meta/fashion_mnist/mlp_torch/seed0.json` … (metadata: sha256 của file mô hình, `split_sha256`, n, seed, tham số, thời gian train, GPU/CPU, phiên bản thư viện, commit; **có commit**)

**Đưa về:**
1. Upload các file `.joblib` lên GitHub Release của repo (hoặc Drive chung), rồi điền link vào trường `url` trong từng file `.json`.
2. Commit các file `.json` qua PR.

**Trên máy chính:** tải các file `.joblib` vào đúng `checkpoints/<dataset>/<model>/`, rồi chạy cùng experiment với `protocol=evaluate`:
```powershell
python -m svmscale.run experiment=fmnist_mlp_torch protocol=evaluate
```
Runner tự tìm metadata, kiểm tra sha256 của file và `split_sha256` của dữ liệu (chặn trường hợp train trên split khác, tức rò rỉ test), rồi chỉ dự đoán. Thiếu file thì runner báo tên file cần tải và `url` của nó.

Kết quả ghi `status=pretrained`: có trong bảng accuracy và kiểm định thống kê, **không lên biểu đồ thời gian huấn luyện và bộ nhớ** vì đo trên phần cứng khác. Thời gian train trên Colab nằm ở cột `t_fit_reported_s`.

Chỉ nạp checkpoint do thành viên nhóm tạo: `joblib.load` có thể chạy code tùy ý trong file.

---

## 5. Dành cho người viết báo cáo và review

### 5.1 Lấy bảng và hình

```powershell
python -m svmscale.analysis.plots --dataset covtype
```
```powershell
python -m svmscale.analysis.stats --dataset covtype --reference rbf_svm
```
`report.py` (sinh bảng Markdown/LaTeX bên dưới) thuộc giai đoạn 2, chưa có.
- `report/tables/hyperparams.md|.tex`: tham số đã chốt và không gian tìm kiếm của mọi mô hình (đọc từ `configs/`).
- `report/tables/results_<dataset>.md|.tex`: accuracy, macro-F1, thời gian, bộ nhớ, mean ± std theo seed.
- `report/tables/stats_<dataset>.md`: McNemar, paired t-test có hiệu chỉnh Holm, khoảng tin cậy 95%.
- `results/figures/<protocol>/<dataset>/`: F1–F7 (playbook §9), `.pdf` để chèn báo cáo, `.png` để xem nhanh, kèm `summary.csv` (số liệu của mọi hình).
- `results/tables/<protocol>/<dataset>/compare_<ref>.csv`: kiểm định so với mô hình tham chiếu.

Hai lệnh này không chạy mô hình nào; chạy trong vài giây.

### 5.2 Số liệu nào là chính thức

- `results/` = số liệu **chính thức**, có commit. Báo cáo chỉ dùng thư mục này. Chỉ máy được giao chạy chính thức mới ghi vào đây, bằng cách đặt `paths.results` trong `configs/local/default.yaml`.
- `results_local/` = **mặc định** cho mọi lần chạy khác (chạy thử, máy chưa cấu hình), không commit, không vào báo cáo.
- Mỗi thư mục `results/<protocol>/<dataset>/` chỉ được có số liệu từ một máy; `plots` và `report` báo lỗi nếu lẫn nhiều máy.
- Dòng `status=pretrained` = mô hình train ở máy khác (kịch bản D), chỉ dùng cho accuracy.

### 5.3 Vì sao một mô hình không xuất hiện trên biểu đồ

`report` và `plots` in ra danh sách bị ẩn kèm lý do: còn `params_status: default` (chưa có file experiment), hoặc có hơn một cấu hình `tuned` cùng tên.

### 5.4 Từ điển cột CSV (các cột hay dùng)

| Cột | Nghĩa |
|---|---|
| `model`, `dataset`, `protocol` | Mô hình, dữ liệu, loại thí nghiệm |
| `n_train`, `seed` | Số mẫu train và seed của lần chạy |
| `status` | `ok`, `timeout` (vượt giới hạn thời gian), `skipped` (bỏ qua vì n nhỏ hơn đã timeout), `skipped_oom_budget` (dự đoán vượt RAM), `error`, `pretrained` |
| `acc`, `macro_f1`, `balanced_acc` | Đo trên tập test cố định |
| `t_fit_s`, `t_pred_s` | Thời gian huấn luyện và dự đoán (giây), đo trên máy chính |
| `peak_mem_mb`, `baseline_mem_mb` | Bộ nhớ đỉnh của tiến trình và bộ nhớ sau khi nạp dữ liệu; phần của mô hình là hiệu hai cột |
| `n_sv` | Số support vector (chỉ SVC) |
| `params_status` | `tuned` hoặc `default` |
| `config_hash`, `src_hash`, `git_commit`, `host` | Truy vết: cấu hình nào, code nào, commit nào, máy nào |
| `n_workers` | Số job chạy song song lúc đo (ảnh hưởng thời gian; nêu trong Limitations) |

### 5.5 Review một PR

- [ ] CI xanh
- [ ] File experiment mới có `params_status: tuned` và tham số khớp với kết quả tune trên **val**
- [ ] Mô hình kernel dùng `${dataset.gamma}`, không tự đặt γ
- [ ] Class mới không tự scale dữ liệu, có `random_state` nếu có ngẫu nhiên
- [ ] Công thức trong code khớp với paper (docstring đầu file ghi công thức và nguồn)
- [ ] Không commit dữ liệu, checkpoint `.joblib`, hay `results_local/`

---

## 6. Quy trình đóng góp

1. Tạo branch từ `main`: `git switch -c feat/rff-custom`.
2. Commit nhỏ, message dạng `feat: ...`, `fix: ...`, `exp: ...`, `docs: ...`.
3. Trước khi push: `ruff check .` và `pytest`.
4. Push và mở PR vào `main`, ghi `Closes #<số issue>`. Chờ CI xanh và một người review.
5. Merge bằng **Rebase and merge** hoặc **Create a merge commit**, không dùng Squash (giữ lịch sử commit của từng người).

CI tự kiểm tra mọi file trong `configs/model/` và `configs/experiment/` có dựng được mô hình không, rồi fit thử mọi mô hình trên dữ liệu giả. CI đỏ thì đọc log, sửa, push lại.

---

## 7. Bản đồ code

Chi tiết từng tầng và interface: [`architecture.md`](architecture.md).

| File | Làm gì | Ai sửa |
|---|---|---|
| `src/svmscale/run.py` | Điểm vào; gọi các tầng bên dưới | Người phụ trách runner |
| `src/svmscale/data/` | Tải, chia, lấy tập con dữ liệu | Người phụ trách runner |
| `src/svmscale/models/builder.py` | Dựng Pipeline từ config, kiểm tra trước khi chạy | Người phụ trách runner |
| `src/svmscale/experiment/` | Sinh job, chạy song song có timeout, đo thời gian và bộ nhớ | Người phụ trách runner |
| `src/svmscale/tracking/` | Ghi CSV, ảnh chụp môi trường, checkpoint | Người phụ trách runner |
| `src/svmscale/analysis/` | Hình, kiểm định, bảng cho báo cáo | Người phụ trách runner; người viết báo cáo góp ý |
| `src/svmscale/models/<tên>.py` | Mô hình tự cài đặt | Người cài mô hình đó |
| `configs/model/*.yaml`, `configs/experiment/*.yaml` | Mô hình và tham số đã tune | Người phụ trách mô hình đó |
| `configs/dataset/`, `preprocess/`, `protocol/` | Dữ liệu, tiền xử lý, giao thức đo | Người phụ trách runner (thay đổi cần cả nhóm đồng ý) |
| `templates/` | File mẫu để copy | Người phụ trách runner |

Muốn thay đổi một file không thuộc phần mình: mở Issue mô tả nhu cầu thay vì sửa trực tiếp.

---

## 8. Lỗi thường gặp

| Thông báo hoặc hiện tượng | Nguyên nhân | Cách sửa |
|---|---|---|
| `Could not override 'model'. No match in the defaults list` | Gõ sai tên file trong `configs/model/` | Kiểm tra tên file, không gõ đuôi `.yaml` |
| `bước k (...): không có tham số 'x'. Tham số hợp lệ: ...` | Tên tham số trong config khác tên trong `__init__` | Sửa tên trong config hoặc trong class |
| `Error locating target 'svmscale.models....'` | Sai đường dẫn class, hoặc file thiếu, hoặc lỗi import trong file | Chạy `python -c "import svmscale.models.<file>"` để thấy lỗi gốc |
| `InterpolationKeyError ... dataset.gamma` | Chạy mà không chọn dataset có `gamma` | Thêm `dataset=<tên>` hoặc dùng `experiment=` |
| Chạy xong ngay, toàn bộ báo `skipped (done)` | Các job này đã có kết quả với đúng cấu hình và code này | Đúng như thiết kế. Muốn chạy lại: `rerun=true` |
| Mọi seed cho kết quả y hệt | Class không có tham số `random_state` | Đổi tên tham số ngẫu nhiên thành `random_state` |
| Mô hình không có trên biểu đồ | `params_status` còn `default`, hoặc hai cấu hình `tuned` trùng tên | Xem danh sách in ra khi chạy `svmscale.analysis.report` (mục 5.3) |
| Kết quả không thấy trong `results/` | Máy này chưa có `configs/local/default.yaml` trỏ `paths.results` vào `results/`, nên kết quả vào `results_local/` | Xem `results_local/`; số liệu chính thức chạy ở máy chính |
| PowerShell báo lỗi cú pháp hoặc Hydra nhận sai giá trị | Thiếu ngoặc kép quanh giá trị có `,` `[` `(` `$` | Bọc cả cụm `key=value` trong ngoặc kép |
| `split_sha256 không khớp` khi evaluate | Checkpoint được train trên split khác | Export lại bằng `protocol=export` trên phiên bản repo hiện tại |
| `MemoryError` với mô hình biến đổi đặc trưng | n × D quá lớn cho số worker hiện tại | Giảm `n_workers` (vd `n_workers=2` trên dòng lệnh), trả về float32, xem playbook §5.4 |
