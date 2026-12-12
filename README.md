# SVM & kernel methods at scale

So sánh SVM tuyến tính, SVM kernel RBF, Random Fourier Features, Nyström, Logistic Regression và MLP
theo **độ chính xác, thời gian huấn luyện và bộ nhớ** khi kích thước dữ liệu tăng
(Covertype, Fashion-MNIST).

> Trạng thái: đang dựng source (đã dựng xong 7/7 bước trong `docs/architecture.md`; chưa chạy thí nghiệm chính thức).

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .[dev]
pre-commit install
```

Trên Linux/macOS: `source .venv/bin/activate`.

## Dữ liệu

Tải và chia cố định (pool / val / test) theo `configs/dataset/*.yaml`. Lần đầu mất vài phút,
cần khoảng 400 MB ổ đĩa:

```powershell
python -m svmscale.data.prepare --verify
```

| Dataset | Split | pool | val | test |
|---|---|---|---|---|
| Covertype | tự chia, stratified, seed 0 | 511 012 | 20 000 | 50 000 |
| Fashion-MNIST | giữ test chuẩn 10k | 50 000 | 10 000 | 10 000 |

## Chạy thí nghiệm

```powershell
python -m svmscale.run model=rbf_svm dataset=covtype protocol=quick
```

Xem trước các job mà không chạy: thêm `dry_run=true`. Chạy nhiều mô hình một lần:
`-m "model=logreg,linear_svm,rbf_svm,rff_svm,nystroem_svm,mlp"`. Cấu hình riêng của máy
(số job song song, tên máy): copy `configs/local/example.yaml` thành `configs/local/default.yaml`.
Chi tiết: [`docs/integration_guide.md`](docs/integration_guide.md).

## Phân tích kết quả

```powershell
python -m svmscale.analysis.plots --dataset covtype
```
```powershell
python -m svmscale.analysis.stats --dataset covtype --reference rbf_svm
```

Mặc định đọc `results/` và giao thức `scaling`; thêm `--root results_local --protocol quick` cho
lần chạy thử, `--include-default` để xem cả mô hình chưa tune. Hình ghi vào
`<root>/figures/<protocol>/<dataset>/`, bảng kiểm định vào `<root>/tables/<protocol>/<dataset>/`.

## Kiểm tra

```powershell
ruff check .
pytest
```

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Kiến trúc code, các tầng, interface |
| [`docs/integration_guide.md`](docs/integration_guide.md) | Thêm mô hình, chạy thí nghiệm, lấy kết quả |
| [`docs/experiment_playbook.md`](docs/experiment_playbook.md) | Quy tắc thực nghiệm rút ra từ các paper |
| [`docs/reference_repos.md`](docs/reference_repos.md) | Các repo research đã tham khảo |
| [`report/literature_review.md`](report/literature_review.md) | Tổng quan tài liệu |

## Tái lập kết quả

Một lệnh chạy lại toàn bộ: chuẩn bị dữ liệu → thí nghiệm → hình → kiểm định.

```powershell
.\scripts\reproduce.ps1 -Mode quick
```
```powershell
.\scripts\reproduce.ps1 -Mode full -Workers 4 -HostLabel <tên-máy>
```

Trên Linux/macOS/Colab: `bash scripts/reproduce.sh quick` hoặc `bash scripts/reproduce.sh full`.

| Chế độ | Làm gì | Ghi vào | Thời gian (máy i7-9750H, 4 worker) |
|---|---|---|---|
| `quick` | n ∈ {1k, 5k}, 1 seed, cả mô hình chưa tune | `results_local/reproduce/` | khoảng 7 phút |
| `full` | protocol `scaling`: n từ 1k đến toàn bộ, 3 seed, timeout 1 giờ | `results/` | nhiều giờ (chạy qua đêm) |

Script chỉ gọi đúng các lệnh ở bảng dưới. Job đã có kết quả được bỏ qua, nên chạy lại sau khi bị
ngắt là an toàn. Tham số khác: `-Datasets covtype`, `-Models rbf_svm,logreg`, `-SkipRun` (chỉ vẽ
lại hình và kiểm định), `-IncludeDefault`.

### Hình và bảng ↔ lệnh tạo ra

Mọi đường dẫn tính từ thư mục kết quả (`results/` ở chế độ full), `<ds>` là `covtype` hoặc
`fashion_mnist`.

| Trong báo cáo | File | Lệnh |
|---|---|---|
| F1. Accuracy / macro-F1 theo n | `figures/scaling/<ds>/F1_acc_vs_n.pdf`, `F1_macro_f1_vs_n.pdf` | `python -m svmscale.analysis.plots --dataset <ds>` |
| F2. Thời gian huấn luyện theo n | `figures/scaling/<ds>/F2_t_fit_vs_n.pdf` | như trên |
| F3. Bộ nhớ đỉnh theo n | `figures/scaling/<ds>/F3_peak_mem_vs_n.pdf` | như trên |
| F4. Accuracy theo thời gian (Pareto) | `figures/scaling/<ds>/F4_acc_vs_t_fit.pdf` | như trên |
| F7. Thời gian dự đoán, số SV theo n | `figures/scaling/<ds>/F7_t_pred_vs_n.pdf`, `F7_n_sv_vs_n.pdf` | như trên |
| Bảng số liệu của các hình | `figures/scaling/<ds>/summary.csv` | như trên |
| Kiểm định so với SVC | `tables/scaling/<ds>/compare_rbf_svm.csv` | `python -m svmscale.analysis.stats --dataset <ds> --reference rbf_svm` |
| Số liệu thô | `scaling/<ds>/<model>.csv`, môi trường máy trong `env/` | `python -m svmscale.run -m "model=..." dataset=<ds>` |

| Tune siêu tham số (heatmap C×γ, bảng chọn) | `figures/tuning/<ds>/tune_<model>.pdf`, `tables/tuning/<ds>/best.csv` | `python -m svmscale.analysis.tuning --dataset <ds>` (lệnh quét: `configs/protocol/tuning.yaml`) |

Chưa có lệnh (sẽ thêm khi chốt thí nghiệm): ablation chuẩn hóa và độ nhạy γ (ngày 8), các hình
của phần xấp xỉ kernel (F5, F6).
