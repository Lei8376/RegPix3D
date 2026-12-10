# Mainline validation

The selected configuration uses four equal-weight 3D propagation steps and
five-orientation pointwise selection, followed by RGB-D/3D selection with
one branch-restricted neighborhood vote. The following results use the same
mainline Epoch 230 checkpoint and the full 312-scene validation split.

| Group | RGB-D / 3D selection with branch vote mIoU / mAcc |
|---|---:|
| ScanNet20 | 60.178 / 71.401 |
| ScanNet200 | 20.382 / 28.761 |
| Head | 37.138 / 50.887 |
| Common | 14.029 / 22.084 |
| Tail | 8.434 / 11.066 |

The separate `v-use-confidence` workflow defaults to four confidence-weighted propagation steps,
five-orientation pointwise selection, and RGB-D/3D cosine selection. Its archived result with
direct output is 59.369 / 71.147 for ScanNet20 and 20.500 / 29.269 for ScanNet200.
Set `branch_vote` in the comparison branch to match this mainline's terminal vote.
