# Hyperparameter tuning: Fashion-MNIST

Hyperparameters fixed for the Fashion-MNIST scaling experiments. Every value here comes from the
committed result files listed under *Sources*; regenerate the tables and figures with
`python -m svmscale.analysis.tuning --dataset fashion_mnist`.

## Protocol

| Item | Setting |
|---|---|
| Data | Fashion-MNIST, 10 classes, 784 pixel features; standard test set kept (pool 50,000 / val 10,000 / test 10,000) |
| Tuning set | Stratified subset of the pool, n = 10,000, seed 0 |
| Evaluation | Accuracy on the **validation** set (the test set is never used for tuning) |
| Preprocessing | `StandardScaler` on all features |
| Selection rule | Highest val accuracy; ties go to the faster fit; timeouts and non-converged fits excluded |
| Machine | `laptop-i7-9750h` (Intel i7-9750H, 6 cores, 32 GB RAM, Windows 11), 1 job at a time, 1 BLAS thread |
| Code | commit `483bbc6`, clean working tree |

## Selected values

| Model | Grid | Configurations | Selected | Val accuracy |
|---|---|---|---|---|
| RBF SVM (`SVC`) | C in 2^{-1, 1, ..., 11}, gamma in (1/784) x 2^{-4, -2, 0, 2, 4} | 35 | **C = 8, gamma\* = 1/784 ≈ 0.00128** | **0.8743** |
| Logistic regression | C in 2^{-15, -13, ..., 5} | 11 | C = 2^-7 = 0.0078 | 0.8438 |
| Linear SVM (`LinearSVC`) | C in 2^{-15, -13, ..., 5} | 11 | C = 2^-7 = 0.0078 | 0.8304 |

No configuration timed out. Three LinearSVC configurations (C ≥ 2) did not converge within
`max_iter` and were excluded. None of the selected values lies on the edge of its grid.

**gamma\* is shared by every kernel model.** It is stored once in
`configs/dataset/fashion_mnist.yaml` (`gamma_status: tuned`) and read by the RBF SVM, Random
Fourier Features and Nyström configs through `${dataset.gamma}`.

## RBF SVM grid (val accuracy)

| C \ gamma | 1/12544 | 1/3136 | **1/784** | 4/784 | 16/784 |
|---|---|---|---|---|---|
| 0.5 | 0.7824 | 0.8203 | 0.8447 | 0.7957 | 0.3365 |
| 2 | 0.8198 | 0.8551 | 0.8697 | 0.8315 | 0.5727 |
| **8** | 0.8501 | 0.8668 | **0.8743** | 0.8327 | 0.5728 |
| 32 | 0.8598 | 0.8671 | 0.8695 | 0.8329 | 0.5728 |
| 128 | 0.8578 | 0.8588 | 0.8682 | 0.8329 | 0.5728 |
| 512 | 0.8520 | 0.8527 | 0.8682 | 0.8329 | 0.5728 |
| 2048 | 0.8407 | 0.8527 | 0.8682 | 0.8329 | 0.5728 |

Heatmap: `results/figures/tuning/fashion_mnist/tune_rbf_svm.pdf`.

## Observations

- **gamma\* equals the default** 1/d (= sklearn's `gamma="scale"` on standardised data), unlike
  Covertype, where it was 4 times the default. With d = 784, 2·d·gamma\* = 2, against 8 on
  Covertype: the Fashion-MNIST kernel is much wider relative to the data, which also means
  Random Fourier Features and Nyström should need fewer components to approximate it.
- **Large gamma collapses.** At 16/784 the SVM keeps almost every point as a support vector
  (about 9.5k of 10k) and accuracy drops to 0.34-0.57 at every C: the kernel is too narrow to
  generalise in 784 dimensions.
- **Large C stops mattering past C ≈ 32** for gamma ≥ 1/784: the accuracy is identical from
  C = 128 to 2048, because no training point is penalised any more.
- **The RBF SVM beats both linear models by 3-4 points** (0.874 vs 0.844 and 0.830), a smaller
  gap than on Covertype (about 6 points).
- **Fit time grows with gamma, not with C**: about 7-11 s up to gamma = 1/784, 25-32 s at 4/784
  and 56-67 s at 16/784, matching the number of support vectors (about 4-5k at gamma\*, 9.5k at
  the largest gamma).
- **LinearSVC slows down sharply with C**: 20 s at the selected C, 200 s at C = 0.125, about
  1000 s (hitting `max_iter`) at C ≥ 2. The default C = 1 is therefore a poor choice on this
  dataset, both in time and in accuracy (0.79 vs 0.83).
- **Logistic regression peaks at C = 2^-7 and 2^-5** (0.8438) and degrades on both sides; the
  smaller C is kept, the faster of the two fits.

## Commands

One configuration per run of the sweep (`-m`), one job at a time, written to the official `results/`:

```powershell
python -m svmscale.run -m protocol=tuning dataset=fashion_mnist model=logreg "model.hparams.C=3.0517578125e-05,0.0001220703125,0.00048828125,0.001953125,0.0078125,0.03125,0.125,0.5,2.0,8.0,32.0" threads_per_job=1 paths.results=results
python -m svmscale.run -m protocol=tuning dataset=fashion_mnist model=linear_svm "model.hparams.C=3.0517578125e-05,0.0001220703125,0.00048828125,0.001953125,0.0078125,0.03125,0.125,0.5,2.0,8.0,32.0" threads_per_job=1 paths.results=results
python -m svmscale.run -m protocol=tuning dataset=fashion_mnist model=rbf_svm "model.hparams.C=0.5,2.0,8.0,32.0,128.0,512.0,2048.0" "dataset.gamma=7.971938775510203e-05,0.00031887755102040814,0.0012755102040816326,0.00510204081632653,0.02040816326530612" threads_per_job=1 paths.results=results
python -m svmscale.analysis.tuning --dataset fashion_mnist
```

## Sources

| File | Contents |
|---|---|
| `results/tuning/fashion_mnist/{rbf_svm,logreg,linear_svm}.csv` | Raw rows, one per configuration |
| `results/tables/tuning/fashion_mnist/best.csv` | Selected configuration per model |
| `results/tables/tuning/fashion_mnist/grid_<model>.csv` | Full grid per model |
| `results/figures/tuning/fashion_mnist/tune_<model>.{pdf,png}` | Heatmap (RBF SVM) and curves (linear models) |
| `configs/dataset/fashion_mnist.yaml`, `configs/experiment/fashion_mnist_*.yaml` | Where the values are fixed |
