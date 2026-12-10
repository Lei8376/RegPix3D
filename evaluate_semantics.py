"""Evaluate a saved Sonata semantic checkpoint on official ScanNet validation scenes."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from point_transformer_v3 import PointTransformerV3
from inference_io import ThermalGuard, counts, load_validation_scene, metrics, save_json, validation_scenes
from semantic_inference import Student, predict, vote_between_branches, wide_graph


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--scenes', nargs='+', help='Optional named validation scenes for a smoke run')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root, output = (Path(config[k]).expanduser().resolve() for k in ('inputs', 'output'))
    checkpoint = Path(config['checkpoint']).expanduser().resolve()
    head_path = Path(config['confidence_head']).expanduser().resolve()
    steps = config.get('propagation_steps', 4)
    if steps not in (0, 4):
        raise ValueError('Choose zero or four propagation steps')
    branch_vote = config.get('branch_vote', False)
    if not isinstance(branch_vote, bool):
        raise ValueError('branch_vote must be true or false')
    rgb = Path(config['rgb_readout']).expanduser().resolve()
    fusion = config.get('orientation_fusion', 'select')
    if fusion not in ('select', 'mean'):
        raise ValueError('orientation_fusion must be select or mean')
    official = validation_scenes(Path(config['validation_list']).expanduser())
    scenes = args.scenes or official
    if not scenes or len(set(scenes)) != len(scenes) or set(scenes)-set(official):
        raise ValueError('Expected unique official validation scenes')
    adapter = root/'inputs/joint-projection.npz'
    digest = sha256(adapter.read_bytes()).hexdigest()
    if digest != config['rgb_query_basis_sha256']:
        raise ValueError('RGB-D readout must use the same query bank as the 3D branch')
    with checkpoint.open('rb') as stream:
        checkpoint_hash = file_digest(stream, 'sha256').hexdigest()
    plan = dict(config=config, scenes=scenes, propagation_steps=steps, checkpoint_sha256=checkpoint_hash,
                confidence_head_sha256=sha256(head_path.read_bytes()).hexdigest())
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
    student.load_state_dict(state['model'])
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    epoch = state['epoch']
    del state
    saved_head = torch.load(head_path, map_location='cpu', weights_only=True)
    channels = saved_head['channels']
    head = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 128), nn.GELU(),
                         nn.Linear(128, 1), nn.Sigmoid()).cuda().eval()
    head.load_state_dict(saved_head['head'])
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
                data = load_validation_scene(root/'validation'/f'{scene}.npz')
                graph = [(p, j, valid) for _, p, j, valid in wide_graph(data)] if branch_vote else None
                predictions = predict(student, data, banks, thermal, official.index(scene), fusion, steps,
                                      graph=graph, confidence_head=head)
                row = {}
                with np.load(rgb/f'{scene}.npz',allow_pickle=False) as archive:
                    ids = archive['f3d_idx']
                    if (ids.ndim != 1 or ids.min(initial=0)<0 or ids.max(initial=-1)>=len(data['coord'])
                            or (np.diff(ids)<=0).any()):
                        raise ValueError(f'{scene}: invalid RGB-D vertex IDs')
                    ids = torch.as_tensor(ids, device='cuda')
                    for n,(score,labels) in predictions.items():
                        image_labels = torch.as_tensor(archive['label'+n],device='cuda',dtype=torch.long)
                        score_key = 'cosine' + n
                        if score_key not in archive.files:
                            score_key = 'confidence' + n  # Historical RGB-D cache stored text cosine under this key.
                        image_score = torch.as_tensor(archive[score_key], device='cuda')
                        if (image_labels.shape != ids.shape or image_score.shape != ids.shape
                                or not torch.isfinite(image_score).all()
                                or ((image_labels<0)|(image_labels>=int(n))).any()):
                            raise ValueError(f'{scene}: invalid RGB-D readout')
                        fused = labels.clone()
                        take = image_score > score[ids]
                        fused[ids[take]] = image_labels[take]
                        if branch_vote:
                            fused = vote_between_branches(fused, labels, ids, image_labels, graph, int(n))
                        variants = {'3d':labels,'rgbd3d':fused}
                        row[n] = {arm:counts(pred.cpu().numpy(),data['truth'+n],int(n)).tolist()
                                  for arm,pred in variants.items()}
                save_json(path,row)
                del predictions, graph
            for n, readouts in json.loads(path.read_text()).items():
                for arm,table in readouts.items():
                    totals[n,arm] += np.array(table)
            completed += 1
            print(f'{completed}/{len(scenes)} {scene}',flush=True)
        results = {n:{arm:{name:metrics(totals[n,arm],mask) for name,mask in masks[n].items()}
                      for arm in arms} for n in banks}
        save_json(output/'results.json',dict(epoch=epoch,scenes=completed,metrics=results))
        save_json(output/'status.json',dict(phase='completed',completed=completed,total=len(scenes)))
    except Exception as error:
        save_json(output/'status.json',dict(phase='failed',completed=completed,total=len(scenes),error=str(error)))
        raise


if __name__ == '__main__':
    main()
