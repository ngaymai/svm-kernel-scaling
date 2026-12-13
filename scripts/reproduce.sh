#!/usr/bin/env bash
# Reproduce every result in the report (Linux/macOS/Colab version of scripts/reproduce.ps1).
#
#   bash scripts/reproduce.sh quick            # pipeline check; writes to results_local/reproduce
#   bash scripts/reproduce.sh full             # real scaling protocol; writes to results/
#
# Optional environment variables: DATASETS, MODELS, WORKERS, RESULTS, HOST_LABEL, REFERENCE, PYTHON,
# TUNED_ONLY=1, SKIP_RUN=1. The runner skips finished jobs, so rerunning is safe.
#
# Each model runs as its own command, from configs/experiment/<dataset>_<model>.yaml when tuned
# values exist, otherwise with its defaults (drawn dashed). On Covertype the kernel
# approximations and the MLP run with 2 parallel jobs (about 14 GB per job at the full pool),
# everything else with 4, one BLAS thread per job; WORKERS forces one value for every model.
# Statistical tests are computed against the RBF SVM and against RFF (5-seed paired t-tests).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-quick}"
DATASETS="${DATASETS:-covtype fashion_mnist}"
MODELS="${MODELS:-logreg linear_svm rbf_svm rff_svm nystroem_svm mlp}"
REFERENCE="${REFERENCE:-rbf_svm}"
PYTHON="${PYTHON:-python}"
TUNED_ONLY="${TUNED_ONLY:-0}"

case "$MODE" in
  quick) PROTOCOL=quick;   RESULTS="${RESULTS:-results_local/reproduce}"; TUNED_ONLY=0 ;;
  full)  PROTOCOL=scaling; RESULTS="${RESULTS:-results}" ;;
  *) echo "MODE must be quick or full" >&2; exit 2 ;;
esac

COMMON=("protocol=$PROTOCOL" "paths.results=$RESULTS")
[[ -n "${HOST_LABEL:-}" ]] && COMMON+=("host_label=$HOST_LABEL")
FILTER=()
[[ "$TUNED_ONLY" != "1" ]] && FILTER+=(--include-default)

model_args() {  # experiment file if tuned values exist, else the default model config
  if [[ -f "configs/experiment/$1_$2.yaml" ]]; then echo "experiment=$1_$2"; else echo "model=$2 dataset=$1"; fi
}
worker_args() {
  if [[ -n "${WORKERS:-}" ]]; then echo "n_workers=$WORKERS"; return; fi
  [[ "$MODE" == full ]] || return 0
  if [[ "$1" == covtype && " rff_svm nystroem_svm mlp " == *" $2 "* ]]; then echo "n_workers=2"; else echo "n_workers=4"; fi
}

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
    for model in $MODELS; do
      # shellcheck disable=SC2046  # model_args/worker_args return space-separated overrides
      step "Run $PROTOCOL on $ds: $model" -m svmscale.run $(model_args "$ds" "$model") $(worker_args "$ds" "$model") "${COMMON[@]}"
    done
  done
fi
for ds in $DATASETS; do
  base=(--root "$RESULTS" --protocol "$PROTOCOL" --dataset "$ds" ${FILTER[@]+"${FILTER[@]}"})
  step "Figures: $ds" -m svmscale.analysis.plots "${base[@]}"
  step "Statistical tests vs $REFERENCE: $ds" -m svmscale.analysis.stats --reference "$REFERENCE" "${base[@]}"
  if [[ " $MODELS " == *" rff_svm "* && "$REFERENCE" != rff_svm ]]; then
    step "Statistical tests vs rff_svm: $ds" -m svmscale.analysis.stats --reference rff_svm \
      --root "$RESULTS" --protocol "$PROTOCOL" --dataset "$ds" --include-default
  fi
done
echo; echo "Done in $((SECONDS - start)) s. Figures: $RESULTS/figures/$PROTOCOL/, tables: $RESULTS/tables/$PROTOCOL/"
