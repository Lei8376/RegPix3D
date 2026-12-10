"""Evaluate V7 on the official ScanNet validation split using JSON configuration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from point_transformer_v3 import PointTransformerV3
from sonata_full_data import ThermalGuard, save_json, split_lists
from train_sonata_v1_masks import counts, load_scene, metrics
from train_sonata_v3_student_pilot import Student
from train_v4_confidence_pilot import load_student_state
from v7_inference import predict


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--scenes', nargs='+', help='Optional named validation scenes for a smoke run')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root, output = (Path(config[k]).expanduser().resolve() for k in ('inputs', 'output'))
    checkpoint = Path(config['checkpoint']).expanduser().resolve()
    weighting = config.get('propagation_weighting', 'confidence')
    if weighting not in ('confidence', 'equal'):
        raise ValueError('propagation_weighting must be confidence or equal')
    head_path = Path(config['confidence_head']).expanduser().resolve() if weighting == 'confidence' else None
    rgb = Path(config['rgb_readout']).expanduser().resolve()
    fusion = config.get('orientation_fusion', 'select')
    if fusion not in ('select', 'mean'):
        raise ValueError('orientation_fusion must be select or mean')
    official = sorted(split_lists()['val'])
    scenes = args.scenes or official
    if not scenes or len(set(scenes)) != len(scenes) or set(scenes)-set(official):
        raise ValueError('Expected unique official validation scenes')
    adapter = root/'inputs/joint-projection.npz'
    digest = sha256(adapter.read_bytes()).hexdigest()
    if digest != config['rgb_query_basis_sha256']:
        raise ValueError('RGB-D readout must use the same query bank as the 3D branch')
    plan = dict(config=config, scenes=scenes, propagation_steps=4, propagation_weighting=weighting,
                checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                confidence_head_sha256=sha256(head_path.read_bytes()).hexdigest() if head_path else None)
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Output directory belongs to a different evaluation')
    save_json(plan_path, plan)
    torch.set_num_threads(2)
    backbone = PointTransformerV3.from_preset('sonata')
    backbone.precision = 'bf16'
    student = Student(backbone).cuda().eval().requires_grad_(False)
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
    load_student_state(state, student)
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    head = None
    if head_path is not None:
        saved = torch.load(head_path, map_location='cpu', weights_only=True)
        head = nn.Sequential(nn.LayerNorm(saved['channels']), nn.Linear(saved['channels'],128), nn.GELU(),
                             nn.Linear(128,1), nn.Sigmoid()).cuda().eval()
        head.load_state_dict(saved['head'])
    with np.load(adapter, allow_pickle=False) as archive:
        query = normalize(torch.as_tensor(archive['query'], device='cuda', dtype=torch.float32),dim=1)
    banks = {'20':query[:20], '200':query[20:]}
    masks = {'20':{'all':np.ones(20,bool)}, '200':{'all':np.ones(200,bool)}}
    with np.load(root/'inputs/eval-text-banks.npz', allow_pickle=False) as archive:
        masks['200'].update({name:archive[name].astype(bool) for name in ('head','common','tail')})
    arms = ('3d', 'rgbd3d')
    totals = {(n, arm): np.zeros((3, int(n)), np.int64) for n in banks for arm in arms}
    thermal = ThermalGuard()
    folder = output/'scenes'
    folder.mkdir(exist_ok=True)
    completed = 0
    try:
        for scene in scenes:
            save_json(output/'status.json', dict(phase='evaluating',completed=completed,total=len(scenes),scene=scene))
            path = folder/f'{scene}.json'
            if not path.exists():
                data = load_scene(root/'validation'/f'{scene}.npz',False)
                predictions = predict(student,head,data,banks,thermal,official.index(scene),fusion)
                row = {}
                with np.load(rgb/f'{scene}.npz',allow_pickle=False) as archive:
                    ids = archive['f3d_idx']
                    if (ids.ndim != 1 or ids.min(initial=0)<0 or ids.max(initial=-1)>=len(data['coord'])
                            or (np.diff(ids)<=0).any()):
                        raise ValueError(f'{scene}: invalid RGB-D vertex IDs')
                    ids = torch.as_tensor(ids, device='cuda')
                    for n,(score,labels) in predictions.items():
                        image_labels = torch.as_tensor(archive['label'+n],device='cuda',dtype=torch.long)
                        image_score = torch.as_tensor(archive['confidence'+n],device='cuda')
                        if (image_labels.shape != ids.shape or image_score.shape != ids.shape
                                or not torch.isfinite(image_score).all()
                                or ((image_labels<0)|(image_labels>=int(n))).any()):
                            raise ValueError(f'{scene}: invalid RGB-D readout')
                        fused = labels.clone()
                        take = image_score > score[ids]
                        fused[ids[take]] = image_labels[take]
                        variants = {'3d':labels,'rgbd3d':fused}
                        row[n] = {arm:counts(pred.cpu().numpy(),data['truth'+n],int(n)).tolist()
                                  for arm,pred in variants.items()}
                save_json(path,row)
                del predictions
            for n, readouts in json.loads(path.read_text()).items():
                for arm,table in readouts.items():
                    totals[n,arm] += np.array(table)
            completed += 1
            print(f'{completed}/{len(scenes)} {scene}',flush=True)
        results = {n:{arm:{name:metrics(totals[n,arm],mask) for name,mask in masks[n].items()}
                      for arm in arms} for n in banks}
        save_json(output/'results.json',dict(epoch=state['epoch'],scenes=completed,metrics=results))
        save_json(output/'status.json',dict(phase='completed',completed=completed,total=len(scenes)))
    except Exception as error:
        save_json(output/'status.json',dict(phase='failed',completed=completed,total=len(scenes),error=str(error)))
        raise


if __name__ == '__main__':
    main()
