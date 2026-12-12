#!/usr/bin/env bash
# Tái lập mọi kết quả trong báo cáo (bản cho Linux/macOS/Colab của scripts/reproduce.ps1).
#
#   bash scripts/reproduce.sh quick            # kiểm tra pipeline, ghi vào results_local/reproduce
#   bash scripts/reproduce.sh full             # chạy thật protocol scaling, ghi vào results/
#
# Biến môi trường tùy chọn: DATASETS, MODELS, WORKERS, RESULTS, HOST_LABEL, REFERENCE, PYTHON,
# INCLUDE_DEFAULT=1, SKIP_RUN=1. Job đã có kết quả được runner tự bỏ qua, nên chạy lại là an toàn.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-quick}"
DATASETS="${DATASETS:-covtype fashion_mnist}"
MODELS="${MODELS:-logreg,linear_svm,rbf_svm,rff_svm,nystroem_svm,mlp}"
REFERENCE="${REFERENCE:-rbf_svm}"
PYTHON="${PYTHON:-python}"
INCLUDE_DEFAULT="${INCLUDE_DEFAULT:-0}"

case "$MODE" in
  quick) PROTOCOL=quick;   RESULTS="${RESULTS:-results_local/reproduce}"; INCLUDE_DEFAULT=1 ;;
  full)  PROTOCOL=scaling; RESULTS="${RESULTS:-results}" ;;
  *) echo "MODE phải là quick hoặc full" >&2; exit 2 ;;
esac

COMMON=("protocol=$PROTOCOL" "paths.results=$RESULTS")
[[ -n "${WORKERS:-}" ]] && COMMON+=("n_workers=$WORKERS")
[[ -n "${HOST_LABEL:-}" ]] && COMMON+=("host_label=$HOST_LABEL")
FILTER=()
[[ "$INCLUDE_DEFAULT" == "1" ]] && FILTER+=(--include-default)

step() {
  echo; echo "==> $1"; shift
  echo "    $PYTHON $*"
  "$PYTHON" "$@"
}

start=$SECONDS
for ds in $DATASETS; do
  step "Chuẩn bị dữ liệu $ds" -m svmscale.data.prepare --dataset "$ds" --verify
done
if [[ "${SKIP_RUN:-0}" != "1" ]]; then
  for ds in $DATASETS; do
    step "Thí nghiệm $PROTOCOL trên $ds" -m svmscale.run -m "model=$MODELS" "dataset=$ds" "${COMMON[@]}"
  done
fi
for ds in $DATASETS; do
  base=(--root "$RESULTS" --protocol "$PROTOCOL" --dataset "$ds" "${FILTER[@]}")
  step "Biểu đồ $ds" -m svmscale.analysis.plots "${base[@]}"
  step "Kiểm định $ds" -m svmscale.analysis.stats --reference "$REFERENCE" "${base[@]}"
done
echo; echo "Xong sau $((SECONDS - start)) s. Hình: $RESULTS/figures/$PROTOCOL/, bảng: $RESULTS/tables/$PROTOCOL/"
