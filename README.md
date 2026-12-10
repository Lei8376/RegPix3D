# RegPix3D · v-use-confidence

`v-use-confidence` evaluates a saved Sonata student and a separate point confidence head with prepared ScanNet inputs and a cached RGB-D branch.

Use a CUDA PyTorch build compatible with the machine and install the remaining
packages into the evaluation environment.

```bash
.venv-student/bin/pip install -r requirements-student.txt
scripts/evaluate.sh --config configs/evaluate_semantics.json
```

Set the paths in the [example configuration](configs/evaluate_semantics.json).
`REGPIX3D_STUDENT_PYTHON` can point to an existing evaluation environment.

| Input | Required contents |
|---|---|
| Validation list | The official ScanNet `scannetv2_val.txt` |
| Prepared input root | `validation/<scene>.npz` with `coord`, `color`, `normal`, `truth20`, and `truth200` in common vertex order |
| Text queries | `inputs/joint-projection.npz` with the common `query` bank and `inputs/eval-text-banks.npz` with ScanNet200 `head`, `common`, and `tail` masks |
| Checkpoint | The complete epoch-230 student for this branch, including its Sonata backbone and semantic projector |
| Confidence head | The matching epoch-230 point confidence head |
| RGB-D readout | Per-scene `f3d_idx`, `label20`, `cosine20`, `label200`, and `cosine200` arrays. Legacy caches store the cosine arrays as `confidence20` and `confidence200`. |
| Query digest | The SHA-256 of the exact `joint-projection.npz` used for the cached RGB-D readout |

The student was trained with confidence-guided cosine distillation and same-point RGB consistency. At inference, the head predicts reliability from the unrotated point cloud. Each of the four steps inside the 3D branch weights its eligible neighbors by `0.25 + 0.75 * scene percentile`. The evaluator takes the highest text cosine across five orientations, then chooses between 3D and RGB-D per point.

The default outputs that selection directly. Enable `branch_vote` to apply the same branch-restricted equal-weight vote as the main branch. This vote accepts only one of the two candidates available at the center point.

On the official 312-scene validation split, the default epoch-230 configuration measured **59.369 / 71.147** on ScanNet20 and **20.500 / 29.269** on ScanNet200 (mIoU / mAcc).
