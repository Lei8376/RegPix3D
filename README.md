# RegPix3D v-no-confience

This branch builds one semantic target per ScanNet vertex and distills it into Sonata using a pointwise cosine loss.

1. Align LSeg pixel features and ODISE region features in the shared 768-dimensional text-anchored space.
2. Project ODISE masks to the mesh. Match a seed mask across camera groups on their jointly visible surface. The shared vertices of strong matches form the core. Expand the candidate mask set using visual agreement and geometric overlap.
3. Grow the region from the core. Camera support and contradiction, local LSeg similarity to the interior and exterior, and 3D surface connectivity govern disputed membership.
4. Compare aligned LSeg and ODISE features with the core reference for each region member. The retained pooling rule increases the ODISE term when its cosine advantage exceeds 0.03, and uses the baseline fusion otherwise. Normalize each point's fused feature before averaging it into a region vector.
5. Average compatible overlapping region vectors. If regions conflict and the best group clears the support margin, average that group. Otherwise use the point's own direct multi-view LSeg and ODISE features. Where a point has no direct ODISE observation, the direct vector uses LSeg. Visible points outside regions can receive nearby compatible region context. Mesh and same-surface completion cover unobserved points.
6. Fine-tune Sonata and its semantic projector with the pointwise cosine loss. As in V6, supervised points are equally weighted within each observation source. When both sources exist, directly observed and filled points have 98% and 2% of the scene loss mass.

## Install and prepare

Follow [setup](docs/setup.md) for the two CUDA environments, authorized ScanNet inputs, teacher weights, and the ODISE cache schema. Run the commands below from this repository with the data paths exported as described there.

```bash
ASSETS="$REGPIX3D_DATA_ROOT/cache/sonata-v1-full"
INPUTS="${REGPIX3D_INPUT_ROOT:-$REGPIX3D_DATA_ROOT/datasets/regpix3d-inputs}"

for split in train val teacher-train-gt; do
  scripts/teacher.sh fetch_sonata_full_assets.py --root "$ASSETS" --split "$split"
done
scripts/teacher.sh prepare_inputs.py geometry --out "$INPUTS"
scripts/teacher.sh prepare_inputs.py validation --out "$INPUTS"
scripts/teacher.sh sonata_eval_banks.py --out "$INPUTS/inputs/eval-text-banks.npz"
scripts/teacher.sh prepare_inputs.py calibration --out "$INPUTS"
```

## Generate targets and train

```bash
scripts/teacher.sh generate_semantic_targets.py \
  --inputs "$INPUTS" --output "$REGPIX3D_DATA_ROOT/datasets/regpix3d-semantic-targets"
scripts/train.sh \
  --inputs "$INPUTS" --targets "$REGPIX3D_DATA_ROOT/datasets/regpix3d-semantic-targets" \
  --weights weights/sonata/inputs/sonata.pth --output runs/student --epochs 230
```

The generator stores FP32 `new-f3d.npy` and `new-meta.npz` with XYZ, RGB, normals and the direct-observation mask. A completed pooled V4/V5 target directory can be passed directly to `--targets`. The trainer reads the same semantic arrays and observation masks from these archives. `--lr-reference` replays the original optimizer-step schedule if its full training record is available. Checkpoints include the optimizer and random state. Repeating the train command resumes the latest saved epoch.

## Evaluate

```bash
scripts/evaluate.sh --config configs/evaluate_semantics.json
```

Set the paths in the JSON file and provide the SHA-256 of the query adapter used by the RGB-D readout. For each validation scene, the RGB-D cache contains sorted `f3d_idx`, `label20`, `cosine20`, `label200` and `cosine200` fields. Historical caches store the last two cosine arrays with a `confidence` prefix. Both layouts use the maximum text cosine for branch selection. Use the same point order and text queries in both branches.

The default evaluation applies four equal-weight feature propagation steps independently to each of five orientations. It selects the highest text cosine across orientations at each point, then compares that score with the RGB-D branch. Metrics exclude GT ignore and report ScanNet20/200 mIoU and mAcc with ScanNet200 head, common and tail.

The archived V6 Epoch 230 checkpoint and scores can be reused under their original settings. That result used `orientation_fusion: mean` and `propagation_steps: 0`. See [historical results](docs/no-confidence-evaluation.md).

## Upstream projects

[LSeg](https://github.com/isl-org/lang-seg) supplies pixel features, [ODISE](https://github.com/NVlabs/ODISE) supplies region evidence, [Sonata](https://github.com/facebookresearch/sonata) supplies the 3D backbone, and [OpenScene](https://github.com/pengsongyou/openscene) supplies the registered ScanNet data layout. Some shared pipeline helpers retain filenames from the earlier [ViewWeave3D implementation](https://github.com/Lei8376/Sonata_OLseg). Follow the upstream terms for code, weights, and data.

## V7 inference

Run the independent validation entry point with an explicit configuration.

```bash
scripts/evaluate.sh --config configs/evaluate_v7.json
```

Set the checkpoint, confidence-head, prepared validation inputs, RGB-D readout cache,
and output paths in the JSON file. Set `rgb_query_basis_sha256` to the SHA-256 of
`inputs/joint-projection.npz` used to generate the RGB-D readout. The readout cache
contains sorted `f3d_idx`, `label20`, `confidence20`, `label200`, and
`confidence200` arrays for each scene. The confidence arrays in this cache are
maximum text cosine scores used for branch selection.

The default configuration processes five deterministic random orientations.
For each orientation, a geometry and semantic graph defines which neighbors
can contribute to four feature propagation steps. The confidence head predicts
a point reliability on the original cloud. Each step uses the donor point's
scene confidence percentile (r_j), with weight `0.25 + 0.75 * r_j` normalized
over eligible neighbors. Each step mixes 20% of the original feature with 80%
of the previous step's weighted neighbor average. Points with fewer than two
eligible neighbors retain their original features.

Each point retains the highest text cosine and its class across the five
orientations. The output uses the RGB-D prediction where its maximum text
cosine exceeds the 3D score. The confidence head uses LayerNorm, Linear(128),
GELU, Linear(1), and Sigmoid on the student's latent point features.

Set `propagation_weighting` to `equal` for the four-step ablation.
Set `orientation_fusion` to `mean` to average unit features across orientations.
[Historical evaluation protocols](docs/v7-inference-val.md) document the
settings used for previous results.

Evaluation accumulates class counts over the selected official validation scenes,
excludes GT ignore points, and reports ScanNet20/200 mIoU and mAcc, including
ScanNet200 head/common/tail. Classes without GT support are excluded from the
mean, matching the existing project evaluator. Completed per-scene counts allow
resuming the same evaluation. Use `--scenes scene0030_00` for a smoke run with a
separate output directory.
