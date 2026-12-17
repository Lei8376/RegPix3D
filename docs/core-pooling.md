# Cross-view core expansion and pooling

This branch replays the paired ODISE-core experiments using cached teacher evidence. It builds the same point sets U once via `SceneAnchors.schedule` over all views. Each run compares four branches on the same scene.

| Output | Region expansion | Reference for dynamic pooling |
|---|---|---|
| B | Original | Original |
| C | Original | Revised |
| **D** | **Revised** | **Original** |
| **E** | **Revised** | **Revised** |

Compare D and E to isolate the pooling change on identical expanded regions. Compare B and D to isolate expansion with original pooling. The original reference combines normalized teachers per valid core point and sums normalized pairs. The revised reference aggregates normalized observations separately for each teacher. If their aggregate cosine is at least 0.04, it combines 35% LSeg and 65% ODISE and normalizes the result. Otherwise it uses ODISE. The revised rule applies to strong cores. Weak regions retain the original rule.

Revised expansion checks neighboring disputed points against this revised reference. Pooling excludes a core member's own contribution when scoring it. An eligible ODISE advantage above 0.03 doubles its calibrated contribution. Both outputs recompute overlap consensus, completion and outside-region decay.

## Run

Use the repository teacher environment with CUDA and set REGPIX3D_LSEG_REPO to the LSeg checkout. Use the same calibrated joint projection and cached frame evidence as the target generator. Each scene needs CACHE/evidence/SCENE with capture.json, mesh.npz and teacher observations, and GEOMETRY/validation/SCENE.npz for validation or GEOMETRY/geometry/train/SCENE.npz for training. Run one scene per process.

```bash
python compare_core_pooling.py --scene scene0559_01 \
  --cache "$SCAN_CACHE/scene0559_01" --geometry "$SCAN_GEOMETRY" \
  --projection "$PROJECTION" --output out/scene0559_01.npz

python compare_core_pooling.py --scene 8194nk5LbLH_region1 \
  --cache "$MP_CACHE" --geometry "$MP_CACHE/geometry" \
  --projection "$PROJECTION" --mp-queries "$MP_QUERIES" \
  --output out/8194nk5LbLH_region1.npz
```

MP_QUERIES is the Matterport21 NPZ with the query matrix under `query`. Predictions such as `D_20` and `E_200` are zero-based class indices in query order. The optional recovery results have an R suffix on the method, e.g. `DR_20`. Use `--save-features` to export all four pre-recovery point fields as separate NPY files. The NPZ also contains point membership counts and expansion diagnostics. Evaluation labels are not required. No datasets or weights are distributed here.
