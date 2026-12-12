#!/usr/bin/env bash
# Reproduce every result in the report (Linux/macOS/Colab version of scripts/reproduce.ps1).
#
#   bash scripts/reproduce.sh quick            # pipeline check; writes to results_local/reproduce
#   bash scripts/reproduce.sh full             # real scaling protocol; writes to results/
#
# Optional environment variables: DATASETS, MODELS, WORKERS, RESULTS, HOST_LABEL, REFERENCE, PYTHON,
# INCLUDE_DEFAULT=1, SKIP_RUN=1. The runner skips finished jobs, so rerunning is safe.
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
  *) echo "MODE must be quick or full" >&2; exit 2 ;;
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
  step "Prepare data: $ds" -m svmscale.data.prepare --dataset "$ds" --verify
done
if [[ "${SKIP_RUN:-0}" != "1" ]]; then
  for ds in $DATASETS; do
    step "Run $PROTOCOL on $ds" -m svmscale.run -m "model=$MODELS" "dataset=$ds" "${COMMON[@]}"
  done
fi
for ds in $DATASETS; do
  base=(--root "$RESULTS" --protocol "$PROTOCOL" --dataset "$ds" "${FILTER[@]}")
  step "Figures: $ds" -m svmscale.analysis.plots "${base[@]}"
  step "Statistical tests: $ds" -m svmscale.analysis.stats --reference "$REFERENCE" "${base[@]}"
done
echo; echo "Done in $((SECONDS - start)) s. Figures: $RESULTS/figures/$PROTOCOL/, tables: $RESULTS/tables/$PROTOCOL/"
