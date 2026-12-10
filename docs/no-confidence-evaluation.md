# Historical V6 validation

The V6 Epoch 230 weights were trained with source-normalized pointwise cosine distillation on the pooled semantic field. The following values are the existing official 312-scene results. Both columns use five-orientation mean features and zero feature propagation.

| Group | 3D mIoU / mAcc | RGB-D / 3D selection mIoU / mAcc |
|---|---:|---:|
| ScanNet20 | 59.750 / 70.055 | 58.982 / 70.644 |
| ScanNet200 | 14.755 / 21.816 | 20.880 / 30.040 |
| Head | 35.226 / 47.921 | 37.023 / 50.614 |
| Common | 6.785 / 13.703 | 14.792 / 24.230 |
| Tail | 0.391 / 1.201 | 9.333 / 13.139 |

The four-step, five-orientation selection configuration has its own evaluation output. The table records the original V6 inference protocol.
