"""Fine-tune Sonata with one cosine distillation objective per point."""

import argparse
import fcntl
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from sonata_full_data import ThermalGuard, save_json, split_lists
from train_sonata_v1_masks import AdaptiveBudget, load_backbone, tensor
from train_sonata_v3_student_pilot import SEMANTIC_SAMPLES, Student, evaluate, sample
from train_v4_student import (
    RecordedV5Rates, ValidationScenes, rotate_scene, scene_orientation,
    train_scene, training_inputs, v5_learning_rate_factor,
)
from v4_f3d_index import read_indexed_field

GROUPS = ('backbone', 'semantic_head')


def source_weights(propagated):
    weight = np.ones(len(propagated), np.float32)
    direct = ~propagated
    counts = int(direct.sum()), int(propagated.sum())
    if all(counts):
        weight[direct] *= .98 / counts[0]
        weight[propagated] *= .02 / counts[1]
    return weight


def read_scene(root, scene, index, *, sequential=False):
    folder = root/scene
    with np.load(folder/'new-meta.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('coord', 'color', 'normal')}
        propagated = archive['unobserved']
    vertices = len(arrays['coord'])
    path = folder/'new-f3d.npy'
    field = read_indexed_field(index/f'{scene}.npz', path) if index is not None else None
    if field is None:
        field = np.load(path, mmap_mode=None if sequential else 'r', allow_pickle=False)
    if (not vertices or field.shape != (vertices, 768) or field.dtype != np.float32
            or propagated.shape != (vertices,) or propagated.dtype != np.bool_
            or any(value.shape != (vertices, 3) or not np.isfinite(value).all() for value in arrays.values())):
        raise ValueError(f'{scene}: invalid semantic training target or vertex order')
    weights = source_weights(propagated)
    return dict(arrays, f3d=field, point_weight=weights, weight_total=float(weights.sum(dtype=np.float64)))


def backward_semantics(model, point, inverse, data, ids, rng, samples):
    selected = sample(np.arange(len(ids)), samples, rng)
    voxels, restore = torch.unique(inverse[tensor(selected)], sorted=True, return_inverse=True)
    latent = model.encode(point)
    student = normalize(model.project(latent[voxels]), dim=1)[restore]
    vertex_ids = ids[selected]
    teacher = normalize(tensor(data['f3d'][vertex_ids]).float(), dim=1)
    error = 1 - (student * teacher).sum(1)
    weight = tensor(data['point_weight'][vertex_ids])
    loss = (error * weight).sum() / data['weight_total'] * (len(ids) / len(selected))
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite pointwise cosine distillation loss')
    loss.backward()
    return float(loss.detach())


def save_checkpoint(path, model, optimizer, epoch):
    temporary = path.with_suffix('.partial')
    torch.save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), temporary)
    temporary.replace(path)


def train(args):
    splits = split_lists()
    scenes = splits['train']
    missing = [s for s in scenes if not all((args.targets/s/name).is_file()
               for name in ('new-meta.npz', 'new-f3d.npy'))]
    if missing:
        raise FileNotFoundError(f'{len(missing)} training targets missing, including {missing[0]}')
    settings_path = args.output/'settings.json'
    settings = {name: str(value.resolve()) if isinstance(value, Path) else value
                for name, value in vars(args).items() if name not in ('output', 'resume_from', 'epochs')}
    if settings_path.exists():
        saved = json.loads(settings_path.read_text())
        if any(saved.get(key) != value for key, value in settings.items()):
            raise ValueError('Settings differ from the saved training run')
    save_json(settings_path, dict(settings, epochs=args.epochs, train=scenes, val=splits['val']))
    rates = RecordedV5Rates(args.lr_reference, args.epochs, scenes) if args.lr_reference else None
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    with torch.random.fork_rng(devices=[]):
        backbone = load_backbone(args.weights, 'bf16')
    model = Student(backbone).cuda()
    base_rates = (2e-5, 3e-4)
    optimizer = torch.optim.AdamW(
        [dict(params=model.backbone.parameters(), lr=base_rates[0]),
         dict(params=model.semantic.parameters(), lr=base_rates[1])],
        betas=(.9, .999), eps=1e-8, weight_decay=.01, foreach=False,
    )
    checkpoints = args.output/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    existing = sorted(checkpoints.glob('epoch-*.pth'))
    resume = existing[-1] if existing else args.resume_from
    start = 0
    if resume:
        state = torch.load(resume, map_location='cpu', mmap=True, weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        start = int(state['epoch'])
        del state
    if start > args.epochs:
        raise ValueError('Latest checkpoint is past the requested end epoch')

    thermal = ThermalGuard()
    budget = AdaptiveBudget(args.voxels)
    indices = {scene: index for index, scene in enumerate(scenes)}
    reader = partial(read_scene, args.targets, index=args.feature_index)
    backward = partial(backward_semantics, samples=args.semantic_samples)
    validation = ValidationScenes(args.inputs/'validation', splits['val'])
    with np.load(args.inputs/'inputs/joint-projection.npz', allow_pickle=False) as archive:
        query = torch.as_tensor(archive['query'], device='cuda')
    banks = {'20': query[:20], '200': query[20:]}
    with np.load(args.inputs/'inputs/eval-text-banks.npz', allow_pickle=False) as archive:
        subsets = {
            '20': {'all': np.ones(20, bool)},
            '200': {
                'all': np.ones(200, bool),
                **{name: archive[name].astype(bool) for name in ('head', 'common', 'tail')},
            },
        }

    status = args.output/'status.json'
    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        order = np.random.default_rng([args.seed, epoch, 0]).permutation(scenes)
        losses = []
        for step, (scene, data) in enumerate(training_inputs(order, reader, args.workers)):
            update = (epoch - 1) * len(scenes) + step
            factor = v5_learning_rate_factor(update, len(scenes), args.decay_epochs) if rates is None else None
            current_rates = rates(update) if rates is not None else [base * factor for base in base_rates]
            for group, rate in zip(optimizer.param_groups, current_rates, strict=True):
                group['lr'] = rate
            common = [args.seed, epoch, indices[scene]]
            angle, mirror = scene_orientation([*common, 2], 'continuous_yaw_mirror')
            oriented = rotate_scene(data, angle, mirror, None)
            loss, _ = train_scene(model, optimizer, oriented, budget, thermal, [*common, 1], backward)
            losses.append(loss)
            if (step + 1) % 20 == 0 or step == 0 or step + 1 == len(scenes):
                row = dict(phase='training', epoch=epoch, step=step+1, steps_per_epoch=len(scenes),
                           scene=scene, loss=float(np.mean(losses[-20:])),
                           learning_rates=dict(zip(GROUPS, current_rates, strict=True)))
                save_json(status, row)
                print(json.dumps(row), flush=True)
            del oriented, data
        save_json(args.output/f'train-epoch-{epoch:04d}.json',
                  dict(epoch=epoch, loss=float(np.mean(losses)), optimizer_steps=epoch*len(scenes)))
        if epoch % args.checkpoint_interval == 0 or epoch == args.epochs:
            save_checkpoint(checkpoints/f'epoch-{epoch:04d}.pth', model, optimizer, epoch)
        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            save_json(status, dict(phase='evaluation', epoch=epoch))
            evaluate(model, validation, banks, subsets, thermal, args.output, epoch)
    save_json(status, dict(phase='completed', epoch=args.epochs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('targets', 'inputs', 'weights', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--feature-index', type=Path)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--lr-reference', type=Path, help='Optional original stepwise learning-rate reference')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--decay-epochs', type=int, default=200)
    parser.add_argument('--checkpoint-interval', type=int, default=5)
    parser.add_argument('--eval-interval', type=int, default=50)
    parser.add_argument('--seed', type=int, default=1463)
    parser.add_argument('--voxels', type=int, default=160000)
    parser.add_argument('--semantic-samples', type=int, default=SEMANTIC_SAMPLES)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if (args.epochs < 1 or args.decay_epochs <= 5 or args.workers < 0 or args.seed < 0
            or min(args.checkpoint_interval, args.eval_interval, args.voxels, args.semantic_samples) < 1):
        parser.error('Invalid epoch, worker, seed, or batch settings')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            train(args)
        except Exception as exc:
            status = args.output/'status.json'
            previous = json.loads(status.read_text()) if status.exists() else {}
            save_json(status, dict(previous, phase='failed', error=str(exc)))
            raise


if __name__ == '__main__':
    main()
