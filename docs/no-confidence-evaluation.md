# Historical V6 validation

The following values are the existing official 312-scene V6 Epoch 230 results.
Both columns use five-orientation mean features and zero feature propagation.

| Group | 3D mIoU / mAcc | RGB-D / 3D selection mIoU / mAcc |
|---|---:|---:|
| ScanNet20 | 59.750 / 70.055 | 58.982 / 70.644 |
| ScanNet200 | 14.755 / 21.816 | 20.880 / 30.040 |
| Head | 35.226 / 47.921 | 37.023 / 50.614 |
| Common | 6.785 / 13.703 | 14.792 / 24.230 |
| Tail | 0.391 / 1.201 | 9.333 / 13.139 |

The selected configuration uses four equal-weight 3D propagation steps and
five-orientation pointwise selection, followed by RGB-D/3D selection with
one branch-restricted neighborhood vote. The following results use the same
V6 Epoch 230 checkpoint and the full 312-scene validation split.

| Group | RGB-D / 3D selection with branch vote mIoU / mAcc |
|---|---:|
| ScanNet20 | 60.178 / 71.401 |
| ScanNet200 | 20.382 / 28.761 |
| Head | 37.138 / 50.887 |
| Common | 14.029 / 22.084 |
| Tail | 8.434 / 11.066 |
