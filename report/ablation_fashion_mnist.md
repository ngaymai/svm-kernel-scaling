# Ablation (E5): gamma sensitivity, Fashion-MNIST

How sensitive are the exact RBF SVM and its two approximations to the kernel width γ on
Fashion-MNIST? This repeats the gamma half of the [Covertype ablation](ablation_covtype.md).
The preprocessing half is not repeated here: every column is a pixel on the same 0–255 scale,
and dropping the scaling with γ* fixed would only repeat Covertype's degenerate case.

## Setup

| Item | Setting |
|---|---|
| Data | Fashion-MNIST, standardised, nested stratified subset of the pool, **n = 10,000**; evaluated on the 10,000-image test set |
| Seeds | 5 per configuration (0–4) |
| Models | SVC (RBF, C = 8): tuned. RFF and Nyström + LinearSVC (D = m = 1000, C = 1): **default, untuned** |
| γ | γ* × {1/16, 1/4, 1, 4, 16}, with γ* = 1/784 (tuned on the validation set, see [`tuning_fashion_mnist.md`](tuning_fashion_mnist.md)) |
| Execution | 4 parallel jobs, 1 BLAS thread per job; machine `laptop-i7-9750h`; commit `37ee76c` (clean) |

Commands:

```powershell
python -m svmscale.run -m experiment=fashion_mnist_rbf_svm protocol=ablation ++model.max_seeds=null "dataset.gamma=7.971938775510203e-05,0.00031887755102040814,0.0012755102040816326,0.00510204081632653,0.02040816326530612" n_workers=4 paths.results=results
python -m svmscale.run -m "model=rff_svm,nystroem_svm" dataset=fashion_mnist protocol=ablation "dataset.gamma=7.971938775510203e-05,0.00031887755102040814,0.0012755102040816326,0.00510204081632653,0.02040816326530612" n_workers=4 paths.results=results
python -m svmscale.analysis.ablation --dataset fashion_mnist
```

## Results

Mean test accuracy over 5 seeds (standard deviations 0.0003–0.009). The sweep is evaluated on the
**test set** to describe sensitivity; it was not used to choose γ.

| γ / γ* | SVC (RBF) | RFF (untuned) | Nyström (untuned) | SVC fit (s) | SVC support vectors |
|---|---|---|---|---|---|
| 1/16 | 0.842 | 0.822 | 0.826 | 20.9 | 4,586 |
| 1/4 | 0.858 | **0.840** | 0.842 | 18.1 | 4,230 |
| **1** | **0.866** | 0.839 | **0.851** | 26.4 | 4,887 |
| 4 | 0.829 | 0.714 | 0.800 | 86.7 | 6,915 |
| 16 | 0.573 | 0.240 | 0.568 | 174.3 | 9,546 |

Figures: `results/figures/ablation/fashion_mnist/F9_gamma_acc.png`, `F9_gamma_t_fit.png`.
Table: `results/tables/ablation/fashion_mnist/gamma.csv`.

## Observations

- **γ\* is the best γ on the test set for the SVC and Nyström.** For RFF, γ*/4 and γ* tie
  (0.840 vs 0.839).
- **A smaller γ costs little, a larger one a lot**, as on Covertype. At γ*/16 every model loses
  1.7–2.5 points; at 16γ* the SVC loses 29 points, Nyström 28 and RFF 60 (RFF falls to 0.24).
- **Unlike Covertype, the exact SVC is not robust to a large γ here** (−29 points at 16γ*,
  against −4.4 on Covertype). With 784 dimensions and γ = 16/784, almost every pair of images is
  "far": the kernel matrix approaches the identity, nearly every training point becomes a support
  vector (9.5k of 10k) and the model stops generalising.
- **Nyström follows the exact kernel much more closely than RFF at large γ** (at 4γ*: Nyström
  −5.1 points, RFF −12.5, SVC −3.6). Nyström's landmarks come from the data, so it keeps the
  kernel's structure on the data even when the kernel is narrow; RFF samples frequencies from
  the kernel's spectrum, which needs far more than D = 1000 features for a narrow kernel.
- **Training cost**: the SVC slows down 6.6x from γ* to 16γ* as support vectors grow; RFF and
  Nyström cost stays flat (13–18 s), since their training does not depend on γ.

## Limitations

- One n (10,000) and test-set evaluation; see the Covertype report.
- RFF and Nyström use default D, m and C; the D or m needed at a given γ is part of Long's
  experiments.

## Sources

| File | Contents |
|---|---|
| `results/ablation/fashion_mnist/*.csv` | Raw rows |
| `results/tables/ablation/fashion_mnist/gamma.csv` | Gamma table |
| `results/figures/ablation/fashion_mnist/` | F9 |
