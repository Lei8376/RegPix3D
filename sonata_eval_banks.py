"""Build the frozen V1 text queries used only by the student evaluator."""

import argparse
from pathlib import Path

import numpy as np
import torch

from audit_full_view_readout import text_prompts
from audit_plan_a_metrics import FREQUENCY_SOURCE, splits
from audit_scannet200_prompts import TEMPLATES, make_banks
from evaluate_scene_fusion import DEFAULT_TSV, load_vocabulary
from sonata_full_data import OUTPUT, save_npz
from validate_plan_a_target import make_banks as baseline_banks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT/'eval-text-banks.npz')
    args = parser.parse_args()
    vocab = load_vocabulary(Path('scene-miou-results/scannet200_constants.py'), DEFAULT_TSV)
    torch.set_num_threads(2)
    names20, names200 = vocab['20'][0], vocab['200'][0]
    _, clip20, native20 = baseline_banks({'20': vocab['20']}, Path('weights'))['20']
    pixel20 = text_prompts(names20)
    pixel200, clip200, native200 = make_banks(names200, Path('weights'))
    i = list(TEMPLATES).index('spaceformer6')
    banks = dict(pixel20=pixel20, clip20=clip20, native20=native20,
                 pixel200=pixel200[0], clip200=clip200[i], native200=native200[i])
    spans = {key: np.isin(names200, list(values))
             for key, values in splits(FREQUENCY_SOURCE, names200).items()}
    save_npz(args.out, names20=np.asarray(names20), names200=np.asarray(names200),
             **spans, **{k: value.cpu().numpy() for k, value in banks.items()})
    print({k: int(v.sum()) for k, v in spans.items()}, flush=True)


if __name__ == '__main__':
    main()
