# Kiến trúc source code

> Tài liệu gốc cho cấu trúc code. `integration_guide.md` (cách dùng) và `plan_nghia_1day.md` (lịch làm) tham chiếu tới đây.
> Trạng thái: **thiết kế, chưa có code.** Đã đối chiếu với các repo research cùng chủ đề: xem [`reference_repos.md`](reference_repos.md).
>
> Quy ước ghi nguồn trong tài liệu này: **[fast_krr]**, **[LHT]** (lightning-hydra-template), **[Falkon]**, **[benchopt]** là chỗ học từ repo đó; không ghi gì là thiết kế riêng của nhóm.

---

## 1. Mục tiêu và nguyên tắc

| Mục tiêu | Nguyên tắc thiết kế |
|---|---|
| Tái lập được (rubric 10%, ĐB 4.3) | Mọi lựa chọn nằm trong config đã commit; mỗi dòng kết quả ghi lại hash config, hash code, commit, máy |
| Đo thời gian và bộ nhớ đúng | Mỗi lần fit chạy trong **một tiến trình con riêng**; tiến trình chính không bao giờ fit |
| Chạy dài không sợ đứt | Kết quả ghi từng dòng (append-only); chạy lại thì tự bỏ qua job đã xong |
| Người khác thêm mô hình không phải sửa runner | Mô hình là danh sách bước có API sklearn, khai trong YAML (`_target_`) |
| Dễ đọc, dễ review | Tách tầng rõ ràng; mỗi module một việc; có type hint và docstring |

Không làm: framework tổng quát, plugin system, database, giao diện web. Đây là repo cho một đề tài.

---

## 2. Cấu trúc thư mục

Theo **src-layout** (chuẩn đóng gói Python, dùng trong phần lớn repo research hiện nay): code là một package cài được bằng `pip install -e .`, nên import giống nhau ở mọi nơi (máy cá nhân, Colab, test, CI).

```
svm-kernel-scaling/
├── pyproject.toml              # metadata, dependency, cấu hình ruff và pytest
├── requirements.txt            # phiên bản cố định để tái lập (pip freeze)
├── README.md
├── .gitignore
├── .pre-commit-config.yaml     # ruff chạy trước mỗi commit [fast_krr]
├── .github/workflows/ci.yml
│
├── configs/                    # Hydra; xem mục 5
│   ├── config.yaml
│   ├── dataset/  preprocess/  model/  protocol/  experiment/
│   ├── paths/                  # mọi đường dẫn [LHT]
│   └── local/                  # cấu hình RIÊNG TỪNG MÁY, không commit [LHT]
│
├── src/svmscale/
│   ├── __init__.py
│   ├── run.py                  # điểm vào chính: python -m svmscale.run ...
│   ├── config.py               # chuyển config sang dict thường, tính hash, kiểm tra schema
│   │
│   ├── data/                   # TẦNG DỮ LIỆU
│   │   ├── datasets.py         # tải dữ liệu thô: covtype, fashion_mnist, toy
│   │   ├── splits.py           # chia test/val/pool cố định, lưu .npy, tính split_sha256
│   │   ├── sampling.py         # tập con lồng nhau, stratified, theo (n, seed)
│   │   └── prepare.py          # CLI: python -m svmscale.data.prepare
│   │
│   ├── models/                 # TẦNG MÔ HÌNH
│   │   ├── builder.py          # dựng Pipeline từ config, gán random_state, kiểm tra trước khi chạy
│   │   └── ...                 # mô hình tự cài đặt (ban đầu trống)
│   │
│   ├── experiment/             # TẦNG THỰC THI
│   │   ├── jobs.py             # Job, sinh danh sách job từ config, sắp thứ tự, bỏ job đã xong
│   │   ├── executor.py         # chạy song song N tiến trình con, timeout, bỏ n lớn sau timeout
│   │   ├── worker.py           # code chạy TRONG tiến trình con: nạp dữ liệu, fit, predict, đo
│   │   ├── measure.py          # đồng hồ, peak RSS (Windows và Linux)
│   │   └── metrics.py          # accuracy, macro-F1, balanced acc; số SV, kích thước mô hình
│   │
│   ├── tracking/               # TẦNG LƯU TRỮ
│   │   ├── results.py          # ResultStore: schema CSV, ghi nối, đọc khóa đã xong
│   │   ├── env.py              # ảnh chụp môi trường: CPU, RAM, phiên bản, BLAS, commit
│   │   └── checkpoints.py      # (giai đoạn 2) export/evaluate mô hình đã train
│   │
│   ├── analysis/               # TẦNG PHÂN TÍCH (chỉ đọc kết quả, không chạy mô hình)
│   │   ├── load.py             # đọc và lọc CSV
│   │   ├── plots.py            # CLI: python -m svmscale.analysis.plots
│   │   ├── stats.py            # CLI: python -m svmscale.analysis.stats
│   │   ├── tuning.py           # CLI: python -m svmscale.analysis.tuning
│   │   └── report.py           # (giai đoạn 2) CLI: bảng Markdown/LaTeX cho báo cáo
│   │
│   └── utils/
│       ├── hashing.py          # hash ổn định cho dict và file
│       ├── issues.py           # Issue, ConfigError: lỗi/cảnh báo config dễ đọc
│       └── logging.py          # cấu hình log chung
│
├── tests/
│   ├── unit/                   # từng module, chạy nhanh
│   └── integration/            # chạy thật trên dữ liệu toy
│
├── scripts/
│   ├── reproduce.ps1           # đúng các lệnh tạo ra mọi hình/bảng trong báo cáo [fast_krr, ReHLine]
│   └── reproduce.sh            # bản cho Linux/Colab
├── notebooks/                  # khám phá; không chứa logic mà code chính dùng
├── docs/
├── data/                       # KHÔNG commit: raw/, processed/
├── results/                    # commit: số liệu dùng cho báo cáo (CSV, figures/, env/)
├── results_local/              # KHÔNG commit: chạy thử, chạy trên máy không được giao chạy chính thức
├── checkpoints/                # KHÔNG commit
└── report/                     # LaTeX báo cáo, tables/
```

**Quy tắc phụ thuộc giữa các tầng** (mũi tên = được import):

```
run.py ─► experiment ─► models ─► (sklearn, numpy)
             │    └───► data
             └────────► tracking
analysis ─► tracking
utils ◄── mọi tầng
```
- `data`, `models`, `tracking` **không import lẫn nhau** và không import `experiment`.
- `analysis` không import `models` hay `experiment`: phân tích chỉ đọc CSV, không bao giờ train.
- Không có biến toàn cục mang trạng thái; mọi thứ truyền qua tham số.

---

## 3. Luồng chạy của một lệnh

```
python -m svmscale.run experiment=covtype_rbf_svm
        │
        ▼
[run.py]  Hydra compose config
        │  config.to_plain(cfg) → dict thường (đã giải ${...})
        ▼
[models/builder.validate]  dựng thử mọi bước, chưa fit ── lỗi → dừng, in file/bước/tham số sai
        ▼
[experiment/jobs.plan]  sinh job (n, seed) từ protocol
        │  bỏ job có khóa đã ok trong ResultStore (trừ rerun=true)
        │  sắp thứ tự: n tăng dần, các seed xen kẽ (để timeout ở n bỏ được n lớn hơn)
        │  dry_run=true → in bảng job (n, seed, key, đã chạy/chưa) rồi thoát [fast_krr]
        ▼
[experiment/executor.execute]  ≤ n_workers tiến trình con cùng lúc
        │   mỗi job: spawn tiến trình mới ──► [worker.run_job]
        │                                     nạp .npy, lấy tập con, đo baseline mem
        │                                     build pipeline, fit (đo giờ), predict (đo giờ)
        │                                     metrics, peak RSS, lưu dự đoán
        │                                     trả dict kết quả qua Queue
        │   quá timeout → kill, status=timeout, đánh dấu skipped cho n lớn hơn cùng seed
        ▼
[tracking/results.append]  mỗi job xong ghi ngay một dòng CSV
        ▼
[run.py]  in tóm tắt: ok / timeout / skipped / error, đường dẫn CSV
```

**Vì sao mỗi job một tiến trình con mới:**
- Peak RSS đo được là của riêng lần fit đó, kể cả bộ nhớ C++ của libsvm.
- Timeout giết được tiến trình; không có cách an toàn nào dừng một hàm `fit` đang chạy trong cùng tiến trình.
- Một lần fit bị tràn bộ nhớ không làm sập cả lượt chạy.

**Chi tiết dễ sai:**
- Số thread BLAS (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) phải đặt **trong môi trường trước khi tiến trình con khởi động**, vì numpy đọc chúng lúc import.
- Windows dùng `spawn`: job phải là dict thường (pickle được), không truyền object Hydra hay mảng lớn. Worker tự nạp dữ liệu từ đĩa.
- Dữ liệu lưu dạng `.npy` float32 để worker nạp bằng `np.load(..., mmap_mode="r")`, nhanh và ít tốn RAM.

---

## 4. Interface từng module

Chỉ ghi chữ ký và trách nhiệm; đây là "hợp đồng" để viết code và viết test.

### data

```python
# datasets.py
SPLIT_TYPE: dict[str, Literal["known", "random"]]   # [Falkon] KnownSplitDataset / RandomSplitDataset
    # fashion_mnist: "known" (giữ test chuẩn 10k của dataset); covtype, toy: "random" (tự chia)
def load_raw(name: str, data_home: Path, **loader_options) -> RawData
    """RawData gồm X (float32), y (int64, nhãn 0..k-1) và, nếu split_type="known", X_test, y_test."""

# splits.py
@dataclass(frozen=True)
class SplitSpec:                       # mọi thông số quyết định một lần chia
    name, split_type, split_seed, val_size, test_size | None, options
    @classmethod
    def from_config(cls, cfg) -> SplitSpec    # từ configs/dataset/<name>.yaml; kiểm tra hợp lệ
def make_split(spec: SplitSpec, root: Path, force: bool = False) -> Path
    """known: giữ test có sẵn, chỉ tách val từ phần train; random: chia stratified cả test và val.
    Lưu root/processed/<name>/{X,y,idx}_{pool,val,test}.npy và meta.json (ghi sau cùng).
    Cùng spec: không làm gì. Khác spec: SplitMismatchError, trừ khi force=True."""
def load_part(name: str, part: Literal["pool", "val", "test"], root: Path, mmap: bool = True) -> tuple[X, y]
def split_sha256(name: str, root: Path) -> str     # đọc từ meta.json
def verify_split(name: str, root: Path) -> bool    # tính lại từ file, so với meta.json
    """Hash theo nội dung mảng (dtype, shape, giá trị); dùng để chặn checkpoint train trên split khác."""

# sampling.py
def nested_subsample(y_pool: np.ndarray, n: int | None, seed: int) -> np.ndarray
    """Chỉ số của tập con stratified. Với cùng seed: n1 < n2 ⇒ subsample(n1) ⊂ subsample(n2).
    n=None: toàn bộ pool."""

# prepare.py  (CLI)
#   python -m svmscale.data.prepare [--dataset ...] [--check] [--verify] [--force]
```

### models

```python
# config.py  (cấp gốc của package; tầng dưới không import Hydra)
def config_dir() -> Path                        # $SVMSCALE_CONFIG_DIR, ./configs, hoặc configs/ của repo
def compose(overrides=()) -> DictConfig         # ghép như dòng lệnh; dùng trong test và công cụ
def to_plain(cfg) -> dict                       # giải ${...}, bỏ khóa hydra, paths thành tuyệt đối
def validate(cfg) -> list[Issue]                # schema từng nhóm + hparams không được dùng + builder.validate
def load(cfg) -> tuple[dict, list[Issue]]       # lỗi → ConfigError liệt kê tất cả
def config_hash(plain) -> str                   # hash dataset + preprocess + model
```

```python
# builder.py
def build_pipeline(preprocess_steps: list[dict], model_steps: list[dict], seed: int) -> Pipeline
    """instantiate từng bước theo _target_; bước nào có tham số random_state thì gán = seed."""
def validate(cfg: dict) -> list[Issue]       # cfg: dict đã giải, dùng preprocess + model
    """Dựng thử, không fit. Issue gồm: file config, chỉ số bước, thông điệp, gợi ý.
    Bắt: không import được class, tham số không tồn tại, thiếu ${...},
    cảnh báo: có tham số 'seed' mà không có 'random_state', có scaler trong model.steps."""
def source_hash(*step_lists: list[dict]) -> str
    """Hash các file trong package svmscale.models mà _target_ trỏ tới (rỗng nếu chỉ dùng sklearn)."""
```

### experiment

```python
# jobs.py
@dataclass(frozen=True)
class Job:
    key: str        # hash(config_hash, src_hash, split_part, n_train, seed)
    n_train: int
    seed: int

def resolve_n_grid(n_grid, pool_size) -> tuple[list[int], list[int]]   # null → pool; bỏ n > pool
def plan(*, config_hash, src_hash, split_part, n_values, seeds, done, rerun) -> tuple[todo, all_jobs]
def describe(all_jobs, todo) -> str                      # bảng in ra khi dry_run=true

# executor.py
def execute(jobs, make_payload, on_result, *, n_workers, timeout_s, threads_per_job=None) -> Summary
    """Mỗi job một tiến trình spawn mới, giao tiếp qua Pipe. Hai giới hạn cùng giá trị timeout_s:
    fit tính từ 'started' (đã nạp dữ liệu), predict tính từ 'fitted'. Fit quá giờ → kill,
    status=timeout, các job chưa chạy cùng seed với n lớn hơn → status=skipped. Predict quá giờ →
    kill, status=timeout nhưng vẫn ghi t_fit_s và không bỏ n lớn hơn (câu hỏi chính là fit được
    đến n nào). Tiến trình con chết bất thường (vd thiếu RAM) → status=error.
    Luồng BLAS mỗi job đặt qua biến môi trường trước khi spawn (mặc định: nhân vật lý / n_workers)."""

# worker.py
def run_job(payload: dict, conn: Connection) -> None
    """Chạy trong tiến trình con: nạp .npy, lấy tập con, dựng pipeline, gửi 'started', fit, gửi
    'fitted' (kèm t_fit, bộ nhớ), predict, đo, lưu dự đoán, gửi 'result'. Không bao giờ raise: lỗi → status=error kèm traceback rút gọn."""

# measure.py   (gọi bên trong tiến trình con của job)
class Timer: ...             # context manager: .elapsed (perf_counter), .cpu (process_time)
def peak_rss_mb() -> float   # Windows: psutil peak_wset; Linux: ru_maxrss (KB); macOS: ru_maxrss (byte)
def current_rss_mb() -> float
class ConvergenceMonitor: ...  # bắt ConvergenceWarning của sklearn: .converged, .messages

# metrics.py
def classification_metrics(y_true, y_pred) -> dict      # acc, macro_f1, balanced_acc
def model_stats(model) -> dict    # n_sv, n_params, n_iter, D_or_m (n_components), model_bytes (pickle)
```

### tracking

```python
# results.py
SCHEMA: list[str]            # danh sách cột cố định, xem playbook §8
DONE_STATUSES = {ok, timeout, skipped, skipped_oom_budget, pretrained}   # error thì chạy lại
def result_path(root, protocol, dataset, model) -> Path   # <root>/<protocol>/<dataset>/<model>.csv
def preds_path(root, protocol, dataset, model, n_train, seed) -> Path
def save_predictions(path, y_pred) -> None
class ResultStore:
    def __init__(self, path: Path): ...      # file có header khác SCHEMA → SchemaMismatchError
    def done_keys(self) -> set[str]          # các key có status ∈ DONE_STATUSES
    def hosts(self) -> set[str]
    def append(self, row: dict) -> None      # từ chối cột lạ, ghi nối, flush + fsync ngay

# env.py
def snapshot(host_label=None) -> dict   # OS, CPU, RAM, GPU, phiên bản thư viện, BLAS, git commit + dirty
def save_snapshot(snap, out_dir) -> Path  # env_<hash>.json; cùng môi trường thì dùng lại file
```

### analysis

```python
# load.py
def load_results(root, protocol, dataset, *, include_default=False, allow_mixed_hosts=False) -> pd.DataFrame
    """Đọc mọi CSV trong <root>/<protocol>/<dataset>/ rồi lọc, mỗi lần lọc đều ghi log:
    nhiều host → MixedHostsError; bỏ params_status=default (trừ include_default);
    mỗi mô hình chỉ giữ config_hash mới nhất; mỗi key chỉ giữ dòng mới nhất."""
def summarize(df, metric, statuses=("ok",)) -> pd.DataFrame   # mean, std, count theo (model, n)
def timeouts(df) -> pd.DataFrame                              # (model, n) có job timeout
def machine_ram_gb(df, root) -> float | None                  # đọc từ env/<env_file>

# plots.py   CLI: python -m svmscale.analysis.plots --dataset covtype [--root --protocol --include-default]
MODEL_STYLE: dict          # màu + marker cố định cho mỗi mô hình (bảng màu đã kiểm tra mù màu)
def plot_metric_vs_n(df, metric="acc") -> Figure     # F1
def plot_time_vs_n(df, metric="t_fit_s") -> Figure   # F2 (log-log, đường ∝n, ∝n², ✕ timeout); F7 t_pred
def plot_memory_vs_n(df, ram_gb=None) -> Figure      # F3 (đường ngang RAM máy)
def plot_pareto(df, metric="acc") -> Figure          # F4 (accuracy theo t_fit, đường bao Pareto)
def plot_n_sv_vs_n(df) -> Figure                     # F7 (#SV theo n)
def summary_table(df) -> pd.DataFrame                # số liệu của mọi hình → summary.csv
# Ghi vào <root>/figures/<protocol>/<dataset>/{F*.png,F*.pdf,summary.csv}

# stats.py   CLI: python -m svmscale.analysis.stats --dataset covtype --reference rbf_svm
def mcnemar_test(y_true, pred_a, pred_b) -> dict     # exact khi b+c<25; diff + CI 95%
def paired_ttest(acc_a, acc_b) -> dict               # chỉ dùng khi ≥ 5 seed chung
def holm(pvalues) -> pd.Series
def compare_to_reference(df, reference, *, results_root, data_root, protocol, dataset) -> pd.DataFrame
# Ghi vào <root>/tables/<protocol>/<dataset>/compare_<reference>.csv

# tuning.py  CLI: python -m svmscale.analysis.tuning --dataset covtype
def load_tuning(root, dataset, protocol="tuning") -> pd.DataFrame  # giữ MỌI cấu hình (điểm lưới)
def best_configs(df, metric="acc") -> pd.DataFrame  # tốt nhất theo val; bằng nhau → fit nhanh hơn;
                                                    # cột at_edge: tham số mà điểm tốt nhất nằm ở mép lưới
def plot_heatmap(df, model) -> Figure               # lưới C×γ; plot_curve cho lưới 1 tham số
# Ghi vào <root>/tables/tuning/<ds>/{best.csv, grid_<model>.csv}, <root>/figures/tuning/<ds>/tune_<model>.*
```

---

## 5. Config (Hydra)

```
configs/
├── config.yaml          # defaults list + khóa chung (rerun, dry_run)
├── paths/default.yaml   # root, data, results, checkpoints [LHT]
├── local/               # <tên>.yaml riêng từng máy, KHÔNG commit; có local/example.yaml để copy [LHT]
├── dataset/             # covtype.yaml, fashion_mnist.yaml, toy.yaml
├── preprocess/          # standard.yaml, none.yaml, minmax.yaml, standard_continuous.yaml (chỉ Covertype)
├── model/               # logreg, linear_svm, rbf_svm, rff_svm, nystroem_svm, mlp
├── protocol/            # scaling, tuning, ablation, quick, smoke (+ export, evaluate ở giai đoạn 2)
└── experiment/          # <dataset>_<model>.yaml: tham số đã tune
```

Schema tối thiểu của từng nhóm (`config.py` kiểm tra khi khởi động):

| Nhóm | Khóa bắt buộc |
|---|---|
| `dataset` | `name`, `split_type` (`known`/`random`), `split_seed`, `val_size`, `gamma`; `test_size` chỉ khi `random`; tùy chọn `gamma_status` (`default`/`tuned`), `loader_options` |
| `paths` | `root`, `data`, `results`, `checkpoints` |
| `local` (tùy chọn) | `host_label`, `n_workers`; có thể ghi đè `paths.*` |
| `preprocess` | `name`, `steps` (list, có thể rỗng) |
| `model` | `name`, `params_status` (`default`/`tuned`), `hparams` (dict), `steps` (list, mỗi bước có `_target_`); tùy chọn `search_space` |
| `protocol` | `name`, `split_part` (`test` hoặc `val`), `n_grid` (null = cả pool), `seeds`, `timeout_s` |
| cấp gốc (`config.yaml`) | `host_label`, `n_workers`, `rerun`, `dry_run`, `save_predictions` |

`config_hash` = hash của `dataset` + `preprocess` + `model` đã giải. `protocol` không nằm trong hash vì nó chỉ quyết định *chạy những job nào*, không đổi kết quả của một job.

**Cấu hình riêng từng máy [LHT].** `config.yaml` có dòng `- optional local: default` trong defaults list: nếu máy có file `configs/local/default.yaml` thì Hydra nạp, không có thì bỏ qua. Thư mục `configs/local/` nằm trong `.gitignore`, trừ `example.yaml`:

```yaml
# configs/local/example.yaml  → copy thành configs/local/default.yaml rồi sửa
host_label: laptop-i7-9750h     # tên máy theo phần cứng, ghi vào CSV và báo cáo
n_workers: 4                    # số job song song hợp với CPU/RAM của máy này
paths:
  data: D:/datasets/svmscale    # tùy chọn: để dữ liệu ở ổ khác
  results: ${paths.root}/results   # chỉ máy được giao chạy chính thức mới trỏ vào results/
```

```yaml
# configs/paths/default.yaml
root: ${hydra:runtime.cwd}
data: ${paths.root}/data
results: ${paths.root}/results_local   # MẶC ĐỊNH an toàn: chạy thử không lẫn vào số liệu báo cáo
checkpoints: ${paths.root}/checkpoints
```
Nhờ vậy, số worker, đường dẫn và việc "kết quả có được tính là chính thức không" là lựa chọn tường minh của từng máy, không phải đoán theo tên máy.

Ví dụ đầy đủ của từng file: xem `integration_guide.md` mục 4.

---

## 6. Lưu kết quả

```
<paths.results>/              # results/ (chính thức) hoặc results_local/ (mặc định), xem mục 5
├── <protocol>/<dataset>/<model.name>.csv   # một dòng mỗi job; schema ở playbook §8
├── preds/<protocol>/<dataset>/<model.name>/<key>.npy   # KHÔNG commit (lớn); dùng cho McNemar
├── env/<host>_<timestamp>.json
└── figures/
```
- Mỗi mô hình một file CSV, nên hai người chạy hai mô hình không bao giờ conflict khi merge.
- Khóa bỏ qua: `key = hash(config_hash, src_hash, n_train, seed)`.
- Ghi nối và flush sau mỗi job: máy tắt giữa chừng chỉ mất job đang chạy.
- **Một thư mục `<protocol>/<dataset>/` chỉ được có một `host`.** `analysis/load.py` báo lỗi nếu phát hiện nhiều máy, vì thời gian và bộ nhớ đo trên máy khác nhau không so được với nhau.
- **Tái lập theo từng hình/bảng [fast_krr, ReHLine]:** `scripts/reproduce.ps1` (và `.sh`) liệt kê đúng các lệnh `svmscale.run` và `svmscale.analysis.*` tạo ra mọi kết quả trong báo cáo, chia theo thí nghiệm. README có bảng "Hình/Bảng trong báo cáo ↔ đoạn nào trong `reproduce.ps1`".

---

## 7. Test và CI

| Test | Kiểm tra |
|---|---|
| `unit/test_sampling.py` | Tập con lồng nhau; đủ lớp; tất định theo seed |
| `unit/test_splits.py` | Test, val, pool không giao nhau; chạy lại ra đúng file (hash không đổi) |
| `unit/test_builder.py` | Gán `random_state`; `validate` bắt đúng tham số sai, class sai, scaler thừa |
| `unit/test_results.py` | Ghi nối đủ cột; `done_keys` đúng; thiếu cột thì báo lỗi |
| `unit/test_configs.py` | **Mọi** file trong `configs/model/` và `configs/experiment/` compose và `validate` không lỗi |
| `integration/test_executor.py` | Một mô hình giả ngủ 5 giây với timeout 1 giây → `status=timeout`, n lớn hơn bị `skipped` |
| `integration/test_smoke.py` | Chạy mọi mô hình trên `dataset=toy protocol=smoke`, CSV có đủ dòng |

**Trên máy từng người [fast_krr]:** `pre-commit` chạy `ruff check --fix` và `ruff format` trên các file vừa sửa mỗi khi `git commit`; lỗi thì commit bị chặn. Cài một lần: `pip install -e .[dev]` rồi `pre-commit install`.

**CI** (`.github/workflows/ci.yml`, mỗi PR và mỗi lần push lên `main`, khoảng 2–3 phút): `pip install -e .[dev]` → `ruff check .` → `ruff format --check .` → `pytest`. CI chạy lại ruff để chặn trường hợp ai đó chưa cài pre-commit.

Test thêm: `unit/test_jobs.py` kiểm tra `dry_run=true` không chạy job nào và in đúng số job còn lại.

---

## 8. Quy ước code

- Python 3.10; type hint cho mọi hàm công khai; docstring ngắn nói *làm gì* và *vì sao*, không lặp lại code.
- Mô hình tự cài đặt: docstring đầu file ghi **công thức và nguồn paper** (để review đối chiếu với báo cáo).
- `ruff` cho lint và format; độ dài dòng 100.
- Không `print` trong thư viện; dùng `logging`. Chỉ CLI mới in ra màn hình.
- Không hard-code đường dẫn; mọi đường dẫn lấy từ config (`paths.data`, `paths.results`).
- Không bắt `Exception` chung chung, trừ trong `worker.run_job` (nơi mọi lỗi phải thành một dòng `status=error`).
- Commit nhỏ, message `feat|fix|exp|docs|test|refactor: ...`.

---

## 9. Điểm mở rộng (chỉ ba chỗ)

| Muốn | Thêm ở đâu | Không cần sửa |
|---|---|---|
| Đổi tham số, ghi tham số đã tune | `configs/experiment/<ds>_<model>.yaml` | Mọi file khác |
| Thêm mô hình ghép từ thư viện có sẵn | `configs/model/<tên>.yaml` | Code |
| Thêm mô hình tự cài đặt | `src/svmscale/models/<tên>.py` + `configs/model/<tên>.yaml` | `run.py`, `experiment/`, `tracking/` |
| Thêm dataset | `data/datasets.py` (một hàm loader) + `configs/dataset/<tên>.yaml` | Phần còn lại |

---

## 10. Thứ tự dựng

| Bước | Dựng | Xong khi | Phục vụ task Excel |
|---|---|---|---|
| 1 | `pyproject.toml`, cấu trúc thư mục, `utils/`, `.pre-commit-config.yaml`, CI rỗng chạy `ruff` + `pytest` | `pip install -e .[dev]`, `pre-commit install`, CI xanh | Ngày 1 |
| 2 | `data/` + test | `python -m svmscale.data.prepare` tạo đủ file; test sampling và splits pass | Ngày 1 |
| 3 | `experiment/measure.py`, `metrics.py`, `tracking/results.py`, `env.py` + test | Đo được peak RSS trên Windows; ResultStore pass test | Ngày 2 |
| 4 | `configs/` (gồm `paths/`, `local/example.yaml`) + `config.py` + `models/builder.py` + test_configs | Mọi model config validate được; không có `local/default.yaml` vẫn chạy | Ngày 2 |
| 5 | `experiment/jobs.py` (có `dry_run`), `worker.py`, `executor.py`, `run.py` + test executor, smoke | `python -m svmscale.run model=logreg dataset=toy protocol=smoke` ra CSV; `dry_run=true` in bảng job; test timeout pass | Ngày 2 |
| 6 | `analysis/load.py`, `plots.py`, `stats.py` | Sinh hình từ CSV của bước 5 | Ngày 6, 10 |
| 7 | README (có bảng Hình/Bảng ↔ lệnh), `scripts/reproduce.ps1` và `.sh`, `templates/`, cập nhật `integration_guide.md` theo lệnh thật | Chạy `reproduce.ps1` trên venv sạch sinh lại được hình | Ngày 11, 12 |
| Giai đoạn 2 | `tracking/checkpoints.py` (export/evaluate), `analysis/report.py` | Khi cần | — |

Sau bước 5 là đủ để chạy toàn bộ thí nghiệm của ngày 3, 4, 5, 8, 9.
