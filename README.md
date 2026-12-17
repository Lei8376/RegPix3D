# RegPix3D

**Core pooling comparison** · [Run original and revised expansion and pooling](docs/core-pooling.md) · [Python entry point](compare_core_pooling.py)

**Open-Vocabulary 3D Semantic Segmentation via Region- and Pixel-Guided Cross-View Mask Fusion**

RegPix3D uses multi-granular visual semantics to build 3D masks from registered RGB-D views. ODISE region evidence helps associate candidate masks across views. Local LSeg pixel evidence resolves disputed point membership. The resulting 3D regions provide evidence for one semantic vector and confidence per mesh vertex. A Sonata student learns from these targets and predicts point features from the 3D point cloud at inference.

## V7 training

V7 reuses the V5 pseudo-targets and fine-tunes Sonata with two pointwise terms. Reliability redistributes the teacher loss within each supervision source. Low-confidence points also use consistency between the student's original prediction and its prediction for the same 3D point after color perturbation. [V7 loss and training commands](docs/v7-training.md)

## V5 method

1. Match ODISE masks across camera groups on shared visible mesh vertices. Use the common vertices to form a core and consult local LSeg features when selecting points for a 3D region.
2. Pool ODISE and LSeg features in each region and resolve overlapping regions in the shared 768-dimensional space. Fill remaining gaps using the V4 pooled recipe. V5 references exactly the same FP32 semantic field and vertex order.
3. Split the camera groups into two disjoint sets. Compare the point features and, when available, the corresponding regional prototypes estimated independently in each half. Rank the scores within the scene and the original confidence tier, then add a continuous adjustment of up to ±0.20. Points without direct observations in both halves retain their original confidence.
4. Fine-tune the full pretrained Sonata backbone with a new semantic head. Train with weighted pointwise cosine distance. Direct and propagated vertices receive 98% and 2% of the base loss budget in scenes containing both sources. After five warmup epochs, gradually increase student-driven reweighting to 0.75 by epoch ten. Four channel-dropout predictions estimate student stability, and reweighting preserves each sampled source's total weight.

The cached ODISE inputs used in the original runs include an upstream vocabulary prior. The shared semantic adapter uses ScanNet20/200 text anchors. Spatial association and continuous confidence use visual features and geometry. At evaluation the student reads the point cloud and uses fixed text queries.

## Install and prepare

Follow [setup](docs/setup.md) for the two CUDA environments, authorized ScanNet inputs, teacher weights, and the ODISE cache schema. Run the commands below from this repository with the data paths exported as described there.

```bash
ASSETS="$REGPIX3D_DATA_ROOT/cache/sonata-v1-full"
INPUTS="${REGPIX3D_INPUT_ROOT:-$REGPIX3D_DATA_ROOT/datasets/regpix3d-inputs}"
export REGPIX3D_V4_POOL_ROOT="$REGPIX3D_DATA_ROOT/datasets/regpix3d/pooled-full"
export REGPIX3D_V5_ROOT="$REGPIX3D_DATA_ROOT/datasets/regpix3d/v5"
RUN="$REGPIX3D_V5_ROOT/student-pretrained-final"

for split in train val teacher-train-gt; do
  scripts/teacher.sh fetch_sonata_full_assets.py --root "$ASSETS" --split "$split"
done
scripts/teacher.sh prepare_inputs.py geometry --out "$INPUTS"
scripts/teacher.sh prepare_inputs.py validation --out "$INPUTS"
scripts/teacher.sh sonata_eval_banks.py --out "$INPUTS/inputs/eval-text-banks.npz"
scripts/teacher.sh prepare_inputs.py calibration --out "$INPUTS"
```

## V7 training targets

The two export commands below share [the V7 target pipeline](v7_target_pipeline.py). It builds cross-view regions, refines membership with LSeg, pools aligned teacher features, resolves overlapping regions, and fills points outside regions. The confidence pass holds the regions fixed and measures semantic agreement between disjoint camera groups. The V7 student uses the resulting point features and confidence arrays.

The production recipe includes weak-core and single-view fallback regions when strong matching fails. These fallback regions support pointwise semantic coverage, including for points outside the strong cores.


A completed pooled V4 export can be reused by setting `REGPIX3D_V4_POOL_ROOT`. To generate that export, run the first command below. Allocate approximately 500 GiB for the original FP32 features. Optional `--storage` paths place features on additional filesystems.

```bash
scripts/teacher.sh run_v4_pooled_full_targets.py --v3 "$INPUTS" --frame-batch 4
scripts/teacher.sh run_v5_confidence.py
scripts/teacher.sh verify_v5_confidence.py
```

The V5 export links to the V4 semantic files and saves new confidence arrays. Keep the original V4 feature files available. Set `REGPIX3D_V5_STORAGE` and `REGPIX3D_V5_SCRATCH` to override the output and temporary storage under the V5 root. The verifier checks every training scene against the original V4 point order and semantic metrics.

## Train Sonata

Run training after `verification.json` reports `phase: completed` and `identical_semantic_counts: true`.

```bash
scripts/train.sh --targets "$REGPIX3D_V5_ROOT/targets" \
  --target-recipe v5-pooled-view-confidence-020 --weights /path/to/sonata.pth \
  --inputs "$INPUTS" --out "$RUN" --checkpoints "$RUN/checkpoints" \
  --epochs 200 --interval 5 --seed 1463 --io-workers 4
```

The V5 defaults use AdamW, peak learning rates of `2e-5` for the backbone and `3e-4` for the head, five epochs of stepwise linear warmup, and one cosine decay to 5% of the peak. Z rotations are sampled continuously between −180° and 180° with probability 0.5. Mirroring is applied independently with probability 0.5. The trainer saves resumable checkpoints and evaluates ScanNet20/200 on the official validation split every five epochs. Repeat the same command to resume.

```bash
.venv-student/bin/python sonata_tensorboard.py --run "$RUN" --log /dev/null
.venv-student/bin/tensorboard --logdir "$RUN/tensorboard"
```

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
