# SVM & kernel methods at scale

So sánh SVM tuyến tính, SVM kernel RBF, Random Fourier Features, Nyström, Logistic Regression và MLP
theo **độ chính xác, thời gian huấn luyện và bộ nhớ** khi kích thước dữ liệu tăng
(Covertype, Fashion-MNIST).

> Trạng thái: đang dựng source (đã xong bước 6/7 trong `docs/architecture.md`).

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

Sẽ bổ sung ở bước 7: `scripts/reproduce.ps1` và bảng đối chiếu hình/bảng trong báo cáo với lệnh tạo ra chúng.
