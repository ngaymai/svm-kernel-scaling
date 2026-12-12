# configs/experiment/

Each `<dataset>_<model>.yaml` file holds the **tuned parameters** of one model on one dataset.
Template and usage: `docs/integration_guide.md`, scenario B.

```yaml
# @package _global_
defaults:
  - override /dataset: covtype
  - override /model: rbf_svm
model:
  params_status: tuned
  hparams:
    C: 8.0
```
