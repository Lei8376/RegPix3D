# RegPix3D

**Open-Vocabulary 3D Semantic Segmentation via Region- and Pixel-Guided Cross-View Mask Fusion**

RegPix3D uses multi-granular visual semantics to build 3D masks from registered RGB-D views. ODISE region evidence helps associate candidate masks across views. Local LSeg pixel evidence resolves disputed point membership. The resulting 3D regions provide evidence for one semantic vector and confidence per mesh vertex. A Sonata student learns from these targets and predicts point features from the 3D point cloud at inference.

## Method

1. **Cross-view region association.** Project the mesh into every valid RGB-D and ODISE view. Match ODISE masks on co-visible points across independent camera groups. Use the shared points as the core of a candidate region and expand its supporting mask pool using geometric overlap and ODISE region similarity.
2. **Pixel-guided 3D mask construction.** Use cross-view votes and mesh connectivity to establish an initial region. Compare LSeg features at disputed vertices with local inside and outside references to admit or reject individual vertices. Repeat across views so surfaces missing from one starting view can still contribute.
3. **Pointwise semantic supervision.** Resolve overlapping region evidence using independent camera support, native ODISE embedding agreement, and local LSeg agreement. For points with resolved regional evidence and direct ODISE observations, mix 35% regional ODISE evidence with 65% direct ODISE evidence. The direct evidence comes from the masks containing the projected point in each view. Fuse the resulting evidence with the point's multi-view LSeg feature in the calibrated 768-dimensional space. Points with unresolved region ownership or outside all regions also fuse their own ODISE observation with LSeg when available. If a point lacks a direct ODISE observation, keep the resolved regional fusion or the LSeg-led fallback, as applicable.
4. **Completion and confidence.** Fill vertices without a strict RGB-D projection from compatible high-confidence donors on the same surface. Use the nearest directly observed vertex along the mesh for remaining gaps and a spatial nearest neighbor for disconnected components. Assign confidence 0.37 to both unprojected vertices and directly observed vertices outside all regions. Unresolved region ownership retains confidence 0.38. Every vertex stores one FP32 feature and one confidence along with its direct-observation flag.
5. **Confidence-weighted distillation.** Initialize from the official Sonata checkpoint. Optimize one pointwise cosine feature loss. In each scene, directly observed and propagated points receive separate loss budgets of 98% and 2%. Validation uses the student point cloud and fixed text queries.

The released path produces a continuous semantic field and confidence. The 3D masks are intermediate regions and may overlap. The cached ODISE inputs used for the original runs include an upstream vocabulary prior. The shared semantic adapter is calibrated on ScanNet20/200 text anchors. Spatial association and point selection use visual evidence and geometry.

## Install and prepare

Follow [setup](docs/setup.md) for the two CUDA environments, authorized ScanNet inputs, teacher weights, and the ODISE cache schema. Run the commands below from this repository with the data paths exported as described there.

```bash
ASSETS="$REGPIX3D_DATA_ROOT/cache/sonata-v1-full"
INPUTS="${REGPIX3D_INPUT_ROOT:-$REGPIX3D_DATA_ROOT/datasets/regpix3d-inputs}"
EXPORT="$REGPIX3D_DATA_ROOT/datasets/regpix3d/selected-v4"
RUN="$REGPIX3D_DATA_ROOT/datasets/regpix3d/student-selected-v4"

for split in train val teacher-train-gt; do
  scripts/teacher.sh fetch_sonata_full_assets.py --root "$ASSETS" --split "$split"
done
scripts/teacher.sh prepare_inputs.py geometry --out "$INPUTS"
scripts/teacher.sh prepare_inputs.py validation --out "$INPUTS"
scripts/teacher.sh sonata_eval_banks.py --out "$INPUTS/inputs/eval-text-banks.npz"
scripts/teacher.sh prepare_inputs.py calibration --out "$INPUTS"
```

## Generate and score targets

```bash
scripts/teacher.sh run_v4_full_targets.py --inputs "$INPUTS" --out "$EXPORT" \
  --indexed-proposals --frame-batch 4 --prefetch-io
```

Use a fresh `EXPORT` directory for this recipe. The manifest and each scene's `ready.json` identify the recipe so a resumed run can verify its targets. The exporter generates all requested scenes before reading any saved targets for semantic evaluation. It writes a pooled report to `$EXPORT/teacher-metrics/summary.json` and a per-scene table to `$EXPORT/teacher-metrics/per-scene.csv`. Metrics include mIoU, mAcc and ScanNet200 head/common/tail, for the whole scene and separately for directly observed and propagated vertices. Teacher evaluation uses the official **training** split.

The full FP32 export needs roughly 500 GiB for feature arrays plus metadata and temporary data. For multiple filesystems, add `--storage /path/to/volume1/targets /path/to/volume2/targets --reserves-gib 30 35 50`. Reserve values apply to the primary output filesystem and the two extra filesystems, in that order. Each scene remains a full point field. Use `--scenes scene0000_00` with a separate output directory for a smoke export.

A larger LSeg frame batch can change near-threshold decisions through normal floating-point variation. Use `--frame-batch 1` throughout a run when reproducing the original single-frame teacher arithmetic. The exporter records the requested frame batch and batch reductions per scene. A reduction preserves image resolution and processes every input frame.

## Train Sonata

```bash
scripts/train.sh --wait-for-export "$EXPORT" --targets "$EXPORT/targets" \
  --inputs "$INPUTS" --out "$RUN" --checkpoints "$RUN/checkpoints" \
  --epochs 300 --interval 5 --propagation-share 0.02
```

The trainer can be queued while teacher generation runs. It starts when the complete export and its matching teacher metrics are available. It trains on the 1,201 official ScanNet training scenes and evaluates on the 312 official validation scenes. Every five epochs it saves a resumable checkpoint and logs ScanNet20/200 metrics from pure point-cloud inference. Repeat the same command to resume from the latest checkpoint.

```bash
.venv-student/bin/python sonata_tensorboard.py --run "$RUN" --log /dev/null
.venv-student/bin/tensorboard --logdir "$RUN/tensorboard"
```

## Upstream projects

[LSeg](https://github.com/isl-org/lang-seg) supplies pixel features, [ODISE](https://github.com/NVlabs/ODISE) supplies region evidence, [Sonata](https://github.com/facebookresearch/sonata) supplies the 3D backbone, and [OpenScene](https://github.com/pengsongyou/openscene) supplies the registered ScanNet data layout. Some shared pipeline helpers retain filenames from the earlier [ViewWeave3D implementation](https://github.com/Lei8376/Sonata_OLseg). Follow the upstream terms for code, weights, and data.
