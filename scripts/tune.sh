#!/usr/bin/env bash
# Hyperparameter tuning on the validation set (protocol=tuning: n = 10k, seed 0, val only).
#
#   bash scripts/tune.sh                      # RFF, Nystroem, MLP on covtype and fashion_mnist
#   MODELS="rbf_svm logreg linear_svm" bash scripts/tune.sh   # re-tune the other models too
#   DRY_RUN=1 bash scripts/tune.sh            # only print the job lists
#
# Environment variables (defaults in brackets):
#   DATASETS  [covtype fashion_mnist]
#   MODELS    [rff_svm nystroem_svm mlp]
#   RESULTS   [results_ptl]   where results go; NOT results/ until the team agrees
#   THREADS   [6]             BLAS threads per job (one job at a time)
#   PYTHON    [python]
#   DRY_RUN   [0]
# Extra arguments are passed to every svmscale.run call (e.g. "protocol.n_grid=[200]").
#
# Grids (log scale, following the LIBSVM practical guide and the search_space in configs/model):
#   rff_svm, nystroem_svm: C in 2^[-5:15:2] (11 values) x D in {500, 1000, 2000, 4000} = 44
#       gamma is NOT tuned: it is the shared gamma* in configs/dataset/<dataset>.yaml
#   mlp: hidden_layer_sizes {128, 256-128, 512-256} x alpha 10^[-5:-2] x lr {3e-4, 1e-3, 3e-3} = 36
#   rbf_svm: C in 2^[-1:11:2] x gamma in (1/d) x 2^[-2:6:2] (fashion_mnist: 2^[-4:4:2]) = 35
#   logreg, linear_svm: C in 2^[-15:5:2] = 11
# Finished configurations are skipped, so an interrupted run can simply be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS="${DATASETS:-covtype fashion_mnist}"
MODELS="${MODELS:-rff_svm nystroem_svm mlp}"
RESULTS="${RESULTS:-results_ptl}"
THREADS="${THREADS:-6}"
PYTHON="${PYTHON:-python}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA=("$@")

pow2() {  # pow2 FROM TO STEP -> comma-separated 2^k values
  "$PYTHON" -c "import sys; a,b,s=map(int,sys.argv[1:]); print(','.join(repr(2.0**k) for k in range(a,b+1,s)))" "$@"
}

gamma_grid() {  # gamma_grid DATASET -> (1/d) x 2^k, k as in the earlier tuning reports
  "$PYTHON" - "$1" <<'PY'
import sys
from omegaconf import OmegaConf
from svmscale.config import config_dir
ds = sys.argv[1]
d = OmegaConf.load(config_dir() / "dataset" / f"{ds}.yaml")["n_features"]
ks = range(-4, 5, 2) if ds == "fashion_mnist" else range(-2, 7, 2)
print(",".join(repr(2.0**k / d) for k in ks))
PY
}

run() {
  local args=(-m svmscale.run -m protocol=tuning n_workers=1 "threads_per_job=$THREADS"
              "paths.results=$RESULTS" "$@" "${EXTRA[@]}")
  [[ "$DRY_RUN" == "1" ]] && args+=(dry_run=true)
  echo; echo "==> $PYTHON ${args[*]}"
  "$PYTHON" "${args[@]}"
}

START=$SECONDS
for ds in $DATASETS; do
  for m in $MODELS; do
    case "$m" in
      rff_svm|nystroem_svm)
        run dataset="$ds" model="$m" "model.hparams.C=$(pow2 -5 15 2)" \
            "model.hparams.n_components=500,1000,2000,4000" ;;
      mlp)
        run dataset="$ds" model=mlp \
            "model.hparams.hidden_layer_sizes=[128],[256,128],[512,256]" \
            "model.hparams.alpha=1e-05,0.0001,0.001,0.01" \
            "model.hparams.learning_rate_init=0.0003,0.001,0.003" ;;
      rbf_svm)
        run dataset="$ds" model=rbf_svm "model.hparams.C=$(pow2 -1 11 2)" \
            "dataset.gamma=$(gamma_grid "$ds")" ;;
      logreg|linear_svm)
        run dataset="$ds" model="$m" "model.hparams.C=$(pow2 -15 5 2)" ;;
      *) echo "Unknown model: $m" >&2; exit 2 ;;
    esac
  done
done

if [[ "$DRY_RUN" != "1" ]]; then
  for ds in $DATASETS; do
    echo; echo "==> Analysis: $ds"
    "$PYTHON" -m svmscale.analysis.tuning --root "$RESULTS" --dataset "$ds"
  done
  echo; echo "Done in $(( (SECONDS - START) / 60 )) min."
  echo "Tables: $RESULTS/tables/tuning/<dataset>/ (best.csv, top_<model>.csv, grid_<model>.csv)"
  echo "Figures: $RESULTS/figures/tuning/<dataset>/"
fi
