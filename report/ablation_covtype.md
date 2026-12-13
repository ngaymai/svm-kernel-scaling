# E5: Preprocessing ablation and gamma sensitivity on Covertype

Two ablations at a fixed training size, to check how much the scaling results depend on two
choices fixed before the main experiment: how features are scaled, and the RBF bandwidth γ.

## Setup

| Item | Setting |
|---|---|
| Data | Covertype, nested stratified subset of the pool, **n = 10,000**; evaluated on the 50,000-sample test set |
| Seeds | 5 per configuration (0–4); the subset and the random features change with the seed |
| Models | SVC (RBF, C = 32), logistic regression (C = 2): tuned. RFF and Nyström + LinearSVC (D = m = 1000, C = 1): **default, untuned** |
| Reference γ | γ* = 4/54 ≈ 0.0741 (tuned with standard scaling, see [`tuning_covtype.md`](tuning_covtype.md)) |
| Execution | 4 workers, 1 BLAS thread per job; machine `laptop-i7-9750h` |
| Test | Paired t-test over the 5 seeds against standard scaling, Holm-corrected over the table |

Commands:

```powershell
python -m svmscale.run -m "experiment=covtype_rbf_svm,covtype_logreg" protocol=ablation "preprocess=none,standard,minmax,standard_continuous" ++model.max_seeds=null n_workers=4 paths.results=results
python -m svmscale.run -m model=rff_svm dataset=covtype protocol=ablation "preprocess=none,standard,minmax,standard_continuous" n_workers=4 paths.results=results
python -m svmscale.run -m experiment=covtype_rbf_svm protocol=ablation ++model.max_seeds=null "dataset.gamma=0.004629629629629629,0.018518518518518517,0.07407407407407407,0.2962962962962963,1.1851851851851851" n_workers=4 paths.results=results
python -m svmscale.run -m "model=rff_svm,nystroem_svm" dataset=covtype protocol=ablation "dataset.gamma=0.004629629629629629,0.018518518518518517,0.07407407407407407,0.2962962962962963,1.1851851851851851" n_workers=4 paths.results=results
python -m svmscale.analysis.ablation --dataset covtype
```

## Preprocessing (γ = γ*)

Mean test accuracy over 5 seeds (± standard deviation), and the difference to standard scaling
with its 95% confidence interval.

| Model | none | standardise all (reference) | standardise continuous only | min-max to [0, 1] |
|---|---|---|---|---|
| SVC (RBF) | 0.488 ± 0.000 | **0.787 ± 0.002** | 0.788 ± 0.001 | 0.744 ± 0.002 |
| RFF + LinearSVC (untuned) | 0.444 ± 0.001 | 0.752 ± 0.001 | **0.759 ± 0.001** | 0.722 ± 0.002 |
| Logistic regression | 0.687 ± 0.001 | **0.723 ± 0.002** | 0.723 ± 0.002 | 0.717 ± 0.002 |

| Model | none vs standard | continuous only vs standard | min-max vs standard |
|---|---|---|---|
| SVC (RBF) | −0.300 [−0.302, −0.297], p_Holm < 1e-4 | +0.001 [−0.001, +0.004], p_Holm = 0.51 | −0.044 [−0.046, −0.042], p_Holm < 1e-4 |
| RFF + LinearSVC | −0.309 [−0.311, −0.306], p_Holm < 1e-4 | +0.006 [+0.004, +0.009], p_Holm = 0.006 | −0.031 [−0.033, −0.029], p_Holm < 1e-4 |
| Logistic regression | −0.037 [−0.040, −0.034], p_Holm < 1e-4 | −0.000 [−0.001, +0.000], p_Holm = 0.51 | −0.006 [−0.007, −0.005], p_Holm < 1e-4 |

Figure: `results/figures/ablation/covtype/F8_preprocessing.png`.

**Observations**

- **Without scaling, and with γ* tuned on standardised features, both kernel models collapse**
  (SVC 0.488, RFF 0.444, close to always predicting the majority class at 0.488). This shows that
  γ must match the scale of the features, not that unscaled data cannot work: an unscaled model
  with its own, much smaller γ would do better. Elevation and the distance columns range over
  thousands, so with γ* every pair of points is "far": the RBF kernel is essentially zero
  everywhere and carries no information. The SVC also becomes 4x slower (25 s vs 6 s) and
  returns the same prediction for every seed (std 0.000). Logistic regression loses much less
  (−3.7 points), but none of its 5 runs converged within the iteration limit.
- **Standardising only the 10 continuous columns is as good as standardising all 54**, slightly
  better for RFF (+0.6 points, significant) and indistinguishable for SVC and logistic
  regression. The 44 binary columns (wilderness area, soil type) are already on a unit scale.
- **Min-max scaling costs 3–4 points for the kernel models**. It shrinks every column to
  [0, 1], so distances shrink and γ* (tuned on standardised data) is now too small: the kernel
  becomes too smooth. Part of this loss is a γ mismatch rather than a property of min-max; it
  would need its own γ tuning to be a fair comparison.
- The main experiment's choice (standardise all columns) is therefore sound; the more targeted
  "continuous only" variant brings at most a small gain.

## Gamma sensitivity (standard scaling)

| γ / γ* | SVC (RBF) | RFF (untuned) | Nyström (untuned) | SVC fit (s) | SVC support vectors |
|---|---|---|---|---|---|
| 1/16 | 0.753 | 0.731 | 0.729 | 4.7 | 6,045 |
| 1/4 | 0.774 | 0.748 | 0.745 | 5.3 | 5,753 |
| **1** | **0.787** | **0.752** | **0.748** | 6.1 | 5,772 |
| 4 | 0.776 | 0.700 | 0.715 | 10.0 | 6,851 |
| 16 | 0.743 | 0.545 | 0.606 | 22.1 | 9,121 |

Mean test accuracy over 5 seeds (standard deviations 0.001–0.004). This sweep is evaluated on the
**test set** to describe sensitivity; it was not used to choose γ (γ* comes from the validation
set). Figures:
`results/figures/ablation/covtype/F9_gamma_acc.png`, `F9_gamma_t_fit.png`.

**Observations**

- **γ\* tuned on the validation set is also the best γ on the test set** for all three models,
  so the tuning transfers.
- **The exact SVC is robust to γ**: a factor 16 either way costs 3.4–4.5 points.
- **The approximations are robust to a smaller γ but break down for a larger one.** At 16γ*,
  RFF loses 20.7 points and Nyström 14.2, against 4.5 for the SVC. A larger γ means a narrower
  kernel, whose feature map needs more random features (RFF) or landmarks (Nyström) to be
  represented with D = m = 1000. This is consistent with Rahimi & Recht: the approximation
  error for a fixed D grows with γ. It also means that the D or m needed by the approximations
  depends on γ, which matters for Long's tuning of D and m.
- **Training cost moves in opposite directions.** The SVC slows down as γ grows (4.7 s → 22 s),
  because a narrower kernel makes more points support vectors (6.0k → 9.1k). RFF speeds up
  (15 s → 7 s): its training cost does not depend on γ, and LinearSVC converges faster on the
  nearly uninformative features. Nyström's cost stays flat.

## Limitations

- One n (10,000). The scaling experiment shows accuracy still rising with n, so the size of
  these effects at 200k may differ.
- RFF and Nyström use default D, m and C. Their absolute accuracies will change after tuning;
  the direction of the effects (scaling matters; large γ hurts the approximations) is unlikely to.
- γ was held at γ* for every preprocessing, which penalises min-max and makes "none"
  degenerate (see above).
- The γ ablation of the approximations varies γ only; the kernel approximation error itself is
  measured in experiment E2 (Long).

## Sources

| File | Contents |
|---|---|
| `results/ablation/covtype/*.csv` | Raw rows (one per model; every configuration in the same file) |
| `results/tables/ablation/covtype/preprocessing.csv` | Preprocessing table with paired t-tests |
| `results/tables/ablation/covtype/gamma.csv` | Gamma table |
| `results/figures/ablation/covtype/` | F8, F9 |

All rows: `git_commit = 1f1a6b3f8af6` (clean), host `laptop-i7-9750h`.
