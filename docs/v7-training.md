# RegPix3D V7 training

V7 consumes the verified V5 export with the `v5-pooled-view-confidence-020` recipe. Each mesh vertex has a 768-dimensional teacher feature, continuous confidence, and a source flag indicating direct observation or propagation. Training fine-tunes the full pretrained Sonata backbone and its semantic head. The loss contains pointwise terms only.

## Confidence and same-point consistency

1. Start with uniform point weights within each source. In scenes with both sources, directly observed points receive 98% of the base weight and propagated points receive 2%.
2. Convert confidence \(c_i\) to reliability \(r_i=\mathrm{clip}((c_i-0.38)/(0.65-0.38),0,1)\). Weight each point's teacher cosine loss by \(0.35+0.65r_i\) and renormalize the teacher weights within each source to preserve its base weight.
3. Weight the same-point cosine consistency term by \(0.25(1-r_i)\) times the base point weight. The second pass changes each RGB channel by a gain sampled from `[0.85, 1.15]` and a bias sampled from `[-12, 12]` in 8-bit color units. It keeps the coordinates, normals, and voxel correspondence fixed. Gradients for this term go through the color-perturbed prediction and the original prediction is detached.

The trainer records semantic and RGB consistency losses separately. Validation uses one forward pass per evaluation shard with the original point attributes and fixed text queries. It reports ScanNet20 and ScanNet200 mIoU and mAcc, including the ScanNet200 head, common, and tail splits.

## Run on ScanNet

Prepare the data and verified V5 pseudo-targets following the repository setup. Use the student environment with a CUDA-enabled PyTorch wheel for your GPU. [Data setup](setup.md)

```bash
export REGPIX3D_DATA_ROOT=/path/to/data
export REGPIX3D_V5_ROOT=/path/to/v5
export REGPIX3D_STUDENT_PYTHON=.venv-student/bin/python
INPUTS=/path/to/prepared/regpix3d-inputs
RUN="$REGPIX3D_DATA_ROOT/datasets/regpix3d/v7/student"

bash scripts/train_v7.sh --targets "$REGPIX3D_V5_ROOT/targets" \
  --weights /path/to/sonata.pth --inputs "$INPUTS" \
  --out "$RUN" --checkpoints "$RUN/checkpoints" \
  --epochs 200 --interval 5 --eval-interval 10 --seed 1463 --io-workers 4
```

The example uses the independent optimizer-step learning-rate schedule with five warmup epochs and cosine decay. `--backbone-lr`, `--head-lr`, and `--lr-decay-epochs` adjust that schedule. To replay the schedule from a matching recorded V5 control, provide `--v5-reference-run /path/to/v5/student-run`. The replay requires that run's settings, learning-rate plans, and per-epoch training records.

Repeat the training command to resume from the latest checkpoint in the run. Add `--validation-manifest /path/to/scenes.json` at the start of a run to use a fixed validation subset. The manifest contains a `scenes` list of official validation scene IDs. For a separate full official validation report of a saved checkpoint, run:

```bash
"$REGPIX3D_STUDENT_PYTHON" evaluate_saved_point_student.py \
  --run "$RUN" --epoch 200 --out "$RUN/official-val"
```

Evaluate with the same scene list to compare checkpoints directly. The full official split contains 312 scenes.
