# Setup and ScanNet input layout

Use a Linux shell on a CUDA machine. Set the environment variables from the repository root. Use absolute paths for external data and dependencies.

```bash
python3.12 -m venv .venv-student
.venv-student/bin/pip install 'torch==2.12.1+cu130' --index-url https://download.pytorch.org/whl/cu130
.venv-student/bin/pip install -r requirements-student.txt

python3.10 -m venv .venv-teacher
.venv-teacher/bin/pip install 'torch==2.9.1+cu130' 'torchvision==0.24.1+cu130' \
  --index-url https://download.pytorch.org/whl/cu130
.venv-teacher/bin/pip install -r requirements-teacher.txt

git clone https://github.com/isl-org/lang-seg third_party/lang-seg
git clone --recursive https://github.com/NVlabs/ODISE third_party/ODISE
git clone https://github.com/facebookresearch/detectron2 third_party/detectron2
git clone https://github.com/cocodataset/panopticapi third_party/panopticapi
```

These commands use the CUDA wheel family used for the source experiments. A supported matching Torch/torchvision build is required for other drivers and GPUs. The cached-mask teacher export uses the LSeg image head and ODISE MaskCLIP. Regenerating ODISE queries additionally requires a working upstream ODISE environment, including the Mask2Former extension and the Stable Diffusion package. Install these following the [ODISE setup instructions](https://github.com/NVlabs/ODISE#installation). Preserve the Torch build when compiling CUDA extensions.

| Variable | Default under the repository | Used for |
|---|---|---|
| `REGPIX3D_DATA_ROOT` | `data` | Data, assets, generated targets, and run directories |
| `REGPIX3D_CHECKPOINT_ROOT` | `data/checkpoints` | Retained student checkpoints |
| `REGPIX3D_RAW_SCANS` | `data/datasets/scannet/raw/scans` | An optional original ScanNet scan tree |
| `REGPIX3D_LABEL_TABLE` | `data/datasets/scannet/scannetv2-labels.combined.tsv` | Raw-category-to-benchmark mappings |
| `REGPIX3D_LSEG_REPO` | `third_party/lang-seg` | LSeg source and its demo checkpoint |
| `REGPIX3D_SONATA_HOME` | `weights/sonata` | Root containing `inputs/sonata.pth` |
| `REGPIX3D_ODISE_REPO` | `third_party/ODISE` | ODISE source |
| `REGPIX3D_DETECTRON2_REPO` | `third_party/detectron2` | Detectron2 source |
| `REGPIX3D_PANOPTICAPI_REPO` | `third_party/panopticapi` | COCO panoptic API source |
| `REGPIX3D_STUDENT_PYTHON` | `.venv-student/bin/python` | Student launcher interpreter |
| `REGPIX3D_TEACHER_PYTHON` | `.venv-teacher/bin/python` | Teacher launcher interpreter |

The commands in the README use this base directory:

```bash
export REGPIX3D_DATA_ROOT="$PWD/data"
```

Set `REGPIX3D_INPUT_ROOT` to point at a different directory for the generated geometry, validation scenes, and semantic adapter.

## Required checkpoints

- Place the official [LSeg demo checkpoint](https://github.com/isl-org/lang-seg#download-demo-model) at `third_party/lang-seg/checkpoints/demo_e200.ckpt`. The environment variable for LSeg changes its base path.
- Place the [ODISE COCO caption checkpoint](https://github.com/NVlabs/ODISE/releases/download/v1.0.0/odise_caption_coco_50e-853cc971.pth) at `weights/odise-caption.pth`. Put [OpenAI CLIP ViT-L/14 @ 336 px](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt) at `weights/ViT-L-14-336px.pt`. The text calibration also loads ViT-B/32 via the OpenAI CLIP package.
- Place the official [Sonata pretrained checkpoint](https://huggingface.co/facebook/sonata) at `weights/sonata/inputs/sonata.pth`, or pass its path with `--weights` at training. The loader verifies the published Sonata preset SHA-256.
- For raw ODISE query export, also stage the [Stable Diffusion v1.3 checkpoint](https://huggingface.co/CompVis/stable-diffusion-v-1-3-original), its v1 inference YAML, and the tokenizer/config for `openai/clip-vit-large-patch14` at `weights/sd-v1-3.ckpt`, `weights/v1-inference.yaml`, and `weights/clip-tokenizer/`, respectively. The tokenizer folder is read with Transformers `from_pretrained`.

## ScanNet and the regional cache

Obtain [authorized ScanNet v2 access](https://github.com/ScanNet/ScanNet#scannet-data) and the registered [OpenScene ScanNet 2D and 3D bundles](https://github.com/pengsongyou/openscene#pre-processed-3d2d-data). Unpack them under `$REGPIX3D_DATA_ROOT/datasets/scannet/`. Place the combined TSV and three official split lists at the locations below.

```text
datasets/
  scannet/
    scannetv2-labels.combined.tsv
    scannet_2d/<scene>/{color/<frame>.jpg,depth/<frame>.png,pose/<frame>.txt}
    scannet_3d/scannetv2_{train,val,test}.txt
    scannet_3d/{train,val}/<scene>_vh_clean_2.pth
  odise_features/<scene>/<frame>_odise.npz
cache/sonata-v1-full/
  assets/train/<scene>/{<scene>_vh_clean_2.ply,<scene>.sens-header}
  assets/val/<scene>/{<scene>_vh_clean_2.labels.ply,<scene>.aggregation.json,<scene>_vh_clean_2.0.010000.segs.json,<scene>.sens-header}
  assets/train-eval/<scene>/{<scene>.aggregation.json,<scene>_vh_clean_2.0.010000.segs.json}
```

Each ODISE archive must contain `masks` with shape `[Q,H,W]` (boolean, in the original RGB raster) and matching finite `mask_embeddings` with shape `[Q,256]`. The original RegPix3D runs used a preprocessed vocabulary-ranked ODISE cache supplied to the project. Use the same cache and frame set for a faithful reproduction.

The raw-query alternative saves every nonempty foreground mask at the decoder's 0-logit threshold, together with its native embedding. It can be used to generate a cache from registered RGB-D frames on a new machine. This changes the upstream selection recipe and may change results. Keep a separate data root or an empty ODISE cache directory for this experiment.

```bash
scripts/teacher.sh export_odise_queries.py --scan-splits train val \
  --source "${REGPIX3D_ODISE_REPO:-$PWD/third_party/ODISE}" --weights "$PWD/weights" \
  --binary-cache --fixed-resolution --out "$REGPIX3D_DATA_ROOT/datasets/odise_features"
```

The image and geometry prep enforces a shared vertex order for paired ScanNet20/200 evaluation. Use the meshes and packed point data from matching ScanNet releases. The full target export may use several hundred GiB across the work and output volumes. A second volume changes storage placement only. The student reduces its active voxel shard budget after an OOM and processes the remaining shards to cover the full scene.
