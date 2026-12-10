# RegPix3D inference without confidence weighting

`v-no-confience` evaluates an existing Sonata semantic checkpoint with the
prepared ScanNet validation inputs and a cached RGB-D branch.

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
| Checkpoint | The complete saved V6 student, including its Sonata backbone and semantic projector |
| RGB-D readout | Per-scene `f3d_idx`, `label20`, `cosine20`, `label200`, and `cosine200` arrays. Legacy caches store the cosine arrays as `confidence20` and `confidence200`. |
| Query digest | The SHA-256 of the exact `joint-projection.npz` used for the cached RGB-D readout |

The V6 weights were trained with pointwise cosine distillation. Inference
applies four steps of equal-weight feature propagation for each of five 3D
orientations. Each point retains the highest text cosine across orientations
and initially selects the higher scoring branch where RGB-D observations exist.

With `branch_vote: true`, the neighbors vote once using these initial labels.
A label needs at least two thirds of the vote and three eligible neighbors.
The vote can switch between a point's existing RGB-D and 3D candidates where
both are available and disagree. At other points the initial label is retained.
The evaluator reports pure 3D and RGB-D/3D results.
It excludes GT ignore and reports mIoU and mAcc for ScanNet20 and ScanNet200,
including Head, Common, and Tail.

The [historical V6 Epoch 230 scores](docs/no-confidence-evaluation.md) correspond
to feature averaging across five orientations with zero propagation. Set
`orientation_fusion` to `mean`, `propagation_steps` to `0`, and `branch_vote`
to `false` for that protocol. The evaluation record also includes the
four-step branch-voting results from the same checkpoint.
