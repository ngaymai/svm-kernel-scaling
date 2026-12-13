# Hyperparameter tuning: Covertype

Hyperparameters fixed for the Covertype scaling experiments. Every value here comes from the
committed result files listed under *Sources*; regenerate the tables and figures with
`python -m svmscale.analysis.tuning --dataset covtype`.

## Protocol

| Item | Setting |
|---|---|
| Data | Covertype, 7 classes, 54 features; fixed split (pool 511,012 / val 20,000 / test 50,000) |
| Tuning set | Stratified subset of the pool, n = 10,000, seed 0 |
| Evaluation | Accuracy on the **validation** set (the test set is never used for tuning) |
| Preprocessing | `StandardScaler` on all features |
| Selection rule | Highest val accuracy; ties go to the faster fit; timeouts and non-converged fits excluded |
| Machine | `laptop-i7-9750h` (Intel i7-9750H, 6 cores, 32 GB RAM, Windows 11), 1 job at a time, 6 BLAS threads (the runner's default at the time) |

## Selected values

| Model | Grid | Configurations | Selected | Val accuracy |
|---|---|---|---|---|
| RBF SVM (`SVC`) | C in 2^{-1, 1, ..., 11}, gamma in (1/54) x 2^{-2, 0, ..., 6} | 35 | **C = 32, gamma\* = 4/54 ≈ 0.0741** | **0.7864** |
| Logistic regression | C in 2^{-15, -13, ..., 5} | 11 | C = 2 | 0.7245 |
| Linear SVM (`LinearSVC`) | C in 2^{-15, -13, ..., 5} | 11 | C = 0.125 | 0.7171 |

No configuration timed out or failed to converge. None of the selected values lies on the edge
of its grid.

**gamma\* is shared by every kernel model.** It is stored once in
`configs/dataset/covtype.yaml` (`gamma_status: tuned`) and read by the RBF SVM, Random Fourier
Features and Nyström configs through `${dataset.gamma}`, so all three use the same kernel.

## RBF SVM grid (val accuracy)

| C \ gamma | 1/216 | 1/54 | **4/54** | 16/54 | 64/54 |
|---|---|---|---|---|---|
| 0.5 | 0.7188 | 0.7318 | 0.7444 | 0.7476 | 0.6754 |
| 2 | 0.7322 | 0.7467 | 0.7676 | 0.7832 | 0.7429 |
| 8 | 0.7427 | 0.7617 | 0.7808 | 0.7844 | 0.7361 |
| **32** | 0.7526 | 0.7704 | **0.7864** | 0.7736 | 0.7347 |
| 128 | 0.7597 | 0.7751 | 0.7770 | 0.7657 | 0.7343 |
| 512 | 0.7661 | 0.7758 | 0.7695 | 0.7585 | 0.7343 |
| 2048 | 0.7693 | 0.7734 | 0.7614 | 0.7575 | 0.7343 |

Heatmap: `results/figures/tuning/covtype/tune_rbf_svm.pdf`.

## Observations

- **gamma\* is 4 times the default** 1/d (= sklearn's `gamma="scale"` on standardised data). A
  narrower (more local) kernel than the default fits Covertype's irregular class boundaries
  better.
- **C and gamma trade off.** The best accuracy follows a diagonal: larger gamma wants smaller C
  (16/54 peaks at C = 8, 1/216 is still rising at C = 2048). The largest gamma (64/54) overfits
  at every C (≤ 0.743).
- **The RBF SVM beats both linear models by about 6 points** on val at n = 10k (0.786 vs 0.724
  and 0.717), so the scaling question is whether that gap survives as n grows and what it costs.
- **Fit time rises sharply at large C** (gamma = 4/54: 5.8 s at C = 0.5, 4.9 s at C = 32, 25 s at
  C = 2048), while prediction time tracks the number of support vectors (about 5.0k-9.4k of 10k
  training points). Both matter for the scaling runs.
- **Logistic regression is flat for C ≥ 0.125** (0.7233-0.7245); any value in that range would do.
  LinearSVC is flat for C ≥ 0.03125 (0.7163-0.7171) and its fit time rises with C (0.6 s to 3.5 s).

## Commands

One configuration per run of the sweep (`-m`), one job at a time, written to the official `results/`:

```powershell
python -m svmscale.run -m protocol=tuning dataset=covtype model=logreg "model.hparams.C=3.0517578125e-05,0.0001220703125,0.00048828125,0.001953125,0.0078125,0.03125,0.125,0.5,2.0,8.0,32.0" n_workers=1 threads_per_job=6 paths.results=results
python -m svmscale.run -m protocol=tuning dataset=covtype model=linear_svm "model.hparams.C=3.0517578125e-05,0.0001220703125,0.00048828125,0.001953125,0.0078125,0.03125,0.125,0.5,2.0,8.0,32.0" n_workers=1 threads_per_job=6 paths.results=results
python -m svmscale.run -m protocol=tuning dataset=covtype model=rbf_svm "model.hparams.C=0.5,2.0,8.0,32.0,128.0,512.0,2048.0" "dataset.gamma=0.004629629629629629,0.018518518518518517,0.07407407407407407,0.2962962962962963,1.1851851851851851" n_workers=1 threads_per_job=6 paths.results=results
python -m svmscale.analysis.tuning --dataset covtype
```

## Sources

| File | Contents |
|---|---|
| `results/tuning/covtype/{rbf_svm,logreg,linear_svm}.csv` | Raw rows, one per configuration |
| `results/tables/tuning/covtype/best.csv` | Selected configuration per model |
| `results/tables/tuning/covtype/grid_<model>.csv` | Full grid per model |
| `results/figures/tuning/covtype/tune_<model>.{pdf,png}` | Heatmap (RBF SVM) and curves (linear models) |
| `configs/dataset/covtype.yaml`, `configs/experiment/covtype_*.yaml` | Where the values are fixed |

Traceability caveats for these rows: `git_commit` refers to commits from before the repository
history was cleaned up, and `config_hash` was computed with an earlier hashing scheme (it then also
covered descriptive keys). The parameter columns (`C`, `gamma`, `preprocess`, `n_train`, `seed`)
fully identify each configuration. `peak_fit_mem_mb` is empty: it was added after tuning.
