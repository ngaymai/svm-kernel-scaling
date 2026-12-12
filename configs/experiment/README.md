# configs/experiment/

Mỗi file `<dataset>_<model>.yaml` ghi **tham số đã tune** của một mô hình trên một dataset.
Mẫu và cách dùng: `docs/integration_guide.md`, kịch bản B.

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
