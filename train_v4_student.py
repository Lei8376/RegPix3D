"""Distill one confidence-weighted V4 semantic feature per point into Sonata."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from project_paths import V3_ROOT
from sonata_full_data import ThermalGuard, save_json, split_lists
from sonata_reliability_consistency import (
    CONSISTENCY_STRENGTH, HIGH_CONFIDENCE, LOW_CONFIDENCE, MINIMUM_DISTILLATION,
    RGB_BIAS_RANGE, RGB_GAIN_RANGE, backward_rgb_consistency, perturb_rgb, reliability_weights,
)
from train_sonata_v1_masks import (
    AdaptiveBudget, MIB, SONATA, cleanup, is_cuda_oom, load_backbone, load_scene,
    partition, point_input, tensor,
)
from train_sonata_v3_student_pilot import SEMANTIC_SAMPLES, Student, evaluate, sample
from train_v4_confidence_pilot import activate_state, persist_state, point_weights
from v4_f3d_index import read_indexed_field
from v4_student_geometry import teacher_with_surface_context, trusted_edges


DEFAULT_INPUTS = V3_ROOT
GIB = 2**30
ORIENTATION_MODES = ('none', 'yaw', 'yaw_mirror', 'yaw45_mirror', 'continuous_yaw_mirror', 'mirror_only')
V5_TARGET_RECIPE = 'v5-pooled-view-confidence-020'
V5_WARMUP_EPOCHS = 5
V5_START_LR_RATIO = .10
V5_MIN_LR_RATIO = .05
V5_ADAPTIVE_RAMP_EPOCHS = 5
ADAPTIVE_MAX_STRENGTH = .75


class RobustStudent(Student):
    def __init__(self, backbone):
        super().__init__(backbone)
        self.robust = nn.Linear(backbone.feature_channels, 768)
        self.register_buffer('robust_center', torch.full((2,), torch.nan))

    def project_robust(self, features):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.robust(features).float()

    @torch.no_grad()
    def update_robust_center(self, stats):
        count, total = tensor(np.sum(stats, axis=0, dtype=np.float32)[:2])
        observed = total / count.clamp_min(1)
        new = torch.where(self.robust_center.isfinite(), .9*self.robust_center+.1*observed, observed)
        self.robust_center.copy_(torch.where(count > 0, new, self.robust_center))


def same_source_mass(weights, factor, sources):
    weighted = weights * factor
    before = weights.new_zeros(2).index_add_(0, sources, weights)
    after = weights.new_zeros(2).index_add_(0, sources, weighted)
    return weighted * (before / after.clamp_min(1e-12))[sources]


def robust_supervision(model, features, restore, teacher, weights, sources, use_adaptive):
    ref = normalize(model.project_robust(features), dim=1)[restore]
    error = 1 - (ref * teacher).sum(1)
    # Cauchy penalty in angular error. Large deviations have reduced gradients.
    robust = .5 * torch.log1p((error / .5).square())
    with torch.no_grad():
        counts = robust.new_zeros(2).index_add_(0, sources, torch.ones_like(robust))
        totals = robust.new_zeros(2).index_add_(0, sources, robust.detach())
        previous = weights
        if use_adaptive:
            center = torch.where(model.robust_center.isfinite(), model.robust_center,
                                 totals / counts.clamp_min(1))
            gate = .30 + .70 * torch.sigmoid((center[sources] - robust.detach()) / .15)
            # Keep the same sampled loss mass per source in every shard.
            weights = same_source_mass(weights, gate, sources)
        shift = torch.stack(((weights-previous).abs().sum(), previous.sum()))
        stats = torch.stack((counts, totals, shift)).cpu().numpy()
    return robust.sum(), weights, stats


@torch.no_grad()
def confident_disagreement(model, features, restore, teacher, confidence, weights, sources, seed,
                           strength=ADAPTIVE_MAX_STRENGTH, audit_sources=False):
    generator = torch.Generator(device=features.device).manual_seed(seed)
    mean = torch.zeros_like(teacher)
    for _ in range(4):
        keep = torch.rand(features.shape, device=features.device, generator=generator) >= .20
        mean += normalize(model.project(features * keep / .80), dim=1)[restore] / 4
    concentration = ((mean.norm(dim=1)-.65) / .35).clamp(0, 1)
    agreement = (normalize(mean, dim=1) * teacher).sum(1)
    reliable = ((confidence-.38) / (.80-.38)).clamp(0, 1)
    difficulty = (.85-agreement).clamp(0, 1)
    factor = 1 + strength * reliable * concentration * difficulty
    revised = same_source_mass(weights, factor, sources)
    changed = (revised - weights).abs()
    if audit_sources:
        shift = torch.stack([weights.new_zeros(2).index_add_(0, sources, mass)
                             for mass in (changed, weights, revised)])
    else:
        shift = torch.stack((changed.sum(), weights.sum()))
    return revised, shift.cpu().numpy()


def visual_rank_loss(student, teacher, confidence, propagated, weights):
    reliable = torch.nonzero((confidence >= .65) & ~propagated).flatten()
    if len(reliable) < 2:
        return student.new_zeros(()), student.new_zeros(2)
    anchor = teacher[reliable]
    prediction = student[reliable]
    with torch.no_grad():
        positions = torch.arange(min(len(reliable), 64), device=teacher.device)
        bank = anchor[positions * len(reliable) // len(positions)]
        teacher_similarity = anchor @ bank.T
        comparable = (teacher_similarity >= .35) & (teacher_similarity <= .82)
        target_margin = .90 * (1 - teacher_similarity)
        correct = (prediction * anchor).sum(1)
        shortfall = target_margin + prediction @ bank.T - correct[:, None]
        hardest = shortfall.masked_fill(~comparable, -torch.inf).argmax(1)
        valid = comparable.any(1)
        target = target_margin.gather(1, hardest[:, None]).squeeze(1)
        direction = anchor - bank[hardest]
    student_margin = (prediction * direction).sum(1)
    violation = (target - student_margin).relu() * valid
    counts = torch.stack((valid.sum(), (violation.detach() > 0).sum())).float()
    return (violation * weights[reliable]).sum(), counts


def wait_for_teacher(args, scenes):
    export = args.wait_for_export
    if args.targets.resolve() != (export / 'targets').resolve():
        raise ValueError('Training targets must match the queued teacher export')
    previous = None
    while True:
        path = export / 'status.json'
        teacher = json.loads(path.read_text()) if path.is_file() else {}
        if teacher.get('phase') == 'completed':
            metrics = json.loads((export / 'teacher-metrics/summary.json').read_text())
            plan = json.loads((export / 'plan.json').read_text())
            targets = json.loads((args.targets / 'summary.json').read_text())
            adapter = args.inputs / 'inputs/joint-projection.npz'
            if (list(scenes) != plan['scenes'] or set(targets) != set(scenes)
                    or teacher.get('completed') != len(scenes) or metrics.get('scenes') != len(scenes)
                    or teacher.get('evaluated') != len(scenes)
                    or metrics.get('split') != 'official train, pseudo-target evaluation'
                    or sha256(adapter.read_bytes()).hexdigest() != plan['calibration_sha256']):
                raise ValueError('Completed export does not match the full V4 student inputs')
            if args.target_recipe and any(row.get('recipe') != args.target_recipe
                                          for row in (teacher, plan, metrics, *targets.values())):
                raise ValueError('Completed export contains a different V4 target recipe')
            return
        state = dict(phase='waiting-for-teacher', epoch=0, total_epochs=args.epochs,
                     teacher_phase=teacher.get('phase', 'pending'),
                     teacher_completed=teacher.get('completed', 0), teacher_total=len(scenes),
                     teacher_evaluated=teacher.get('evaluated', 0))
        if teacher.get('error'):
            state['teacher_error'] = teacher['error']
        if previous != state:
            save_json(args.out / 'status.json', state)
            previous = state
        time.sleep(30)


class CheckpointStore:
    def __init__(self, index, locations, backbone_sha256=None):
        self.index = index.resolve()
        self.backbone_sha256 = backbone_sha256
        self.locations = [(Path(path).resolve(), int(reserve) * GIB)
                          for path, reserve in locations]
        if any(reserve < 0 for _, reserve in self.locations):
            raise ValueError('Checkpoint reserves must be nonnegative')

    def initialize(self):
        self.index.mkdir(parents=True, exist_ok=True)
        for root, _ in self.locations:
            root.mkdir(parents=True, exist_ok=True)
            for checkpoint in root.glob('epoch-*.pth'):
                self.publish(checkpoint)

    def publish(self, checkpoint):
        link = self.index / checkpoint.name
        if link.is_symlink() or link.exists():
            if link.resolve(strict=True) != checkpoint:
                raise ValueError(f'Conflicting checkpoint destinations for {checkpoint.name}')
        else:
            link.symlink_to(checkpoint)

    def existing(self):
        return sorted(self.index.glob('epoch-*.pth'), key=lambda path: int(path.stem.split('-')[-1]))

    def save(self, model, optimizer, epoch):
        if not self.locations:
            persist_state(self.index / f'epoch-{epoch:04d}.pth', model, optimizer, epoch,
                          backbone_sha256=self.backbone_sha256)
            return
        available = [(shutil.disk_usage(root).free - reserve, root) for root, reserve in self.locations]
        free, root = max(available)
        if free < 2 * GIB:
            raise OSError('All V4 student checkpoint volumes are below the configured free-space reserve')
        path = root / f'epoch-{epoch:04d}.pth'
        persist_state(path, model, optimizer, epoch, backbone_sha256=self.backbone_sha256)
        self.publish(path)


def read_target(root, scene, propagation_share, weighting='source_confidence', geometry_share=0.,
                robust=False, disagreement=False, visual_rank=False, *, sequential=False, index=None,
                ignore_confidence=False, include_reliability=False, reliability_consistency=False):
    folder = root / scene
    with np.load(folder / 'new-meta.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in ('coord', 'color', 'normal')}
        propagated = archive['unobserved']
        confidence = np.ones(len(propagated), np.float32) if ignore_confidence else archive['confidence']
        edges = archive['edges'] if geometry_share else None
    override = folder / 'confidence.npy'
    has_override = not ignore_confidence and override.is_file()
    if has_override:
        confidence = np.load(override, allow_pickle=False)
    n = len(data['coord'])
    source = folder / 'new-f3d.npy'
    field = read_indexed_field(index / f'{scene}.npz', source) if index is not None else None
    indexed = field is not None and field.shape == (n, 768)
    if not indexed:
        field = np.load(source, mmap_mode=None if sequential else 'r', allow_pickle=False)
    if (not n or field.shape != (n, 768) or field.dtype != np.float32
            or any(points.shape != (n, 3) for points in data.values())
            or confidence.shape != (n,) or propagated.shape != (n,)
            or propagated.dtype != np.bool_ or not np.isfinite(confidence).all()
            or not ((confidence >= 0) & (confidence <= 1)).all()):
        raise ValueError(f'{scene}: invalid V4 point supervision')
    weight = point_weights(confidence, propagated, weighting, propagation_share)
    weight_total = float(weight.sum(dtype=np.float64))
    if reliability_consistency:
        weight, consistency = reliability_weights(weight, confidence, propagated)
        data.update(consistency_weight=consistency, rgb_consistency_stats=[])
    if geometry_share:
        if (edges.ndim != 2 or edges.shape[1] != 2 or edges.min(initial=0) < 0
                or edges.max(initial=-1) >= n or not np.issubdtype(edges.dtype, np.integer)):
            raise ValueError(f'{scene}: invalid surface edges')
        data.update(confidence=confidence, geometry_stats=[],
                    trusted_edges=trusted_edges(data['coord'], data['normal'], edges,
                                                confidence, propagated))
    if robust:
        data.update(propagated=propagated, robust_stats=[])
    if disagreement or visual_rank or include_reliability:
        data.update(confidence=confidence, propagated=propagated)
    if disagreement:
        data['disagreement_stats'] = []
    if has_override or ignore_confidence or reliability_consistency:
        data['source_weight_budget'] = [
            float(weight[~propagated].sum(dtype=np.float64)) / weight_total,
            float(weight[propagated].sum(dtype=np.float64)) / weight_total,
        ]
    if visual_rank:
        data['visual_rank_stats'] = []
    return dict(data, f3d=field, point_weight=weight, indexed_target=indexed,
                weight_total=weight_total)


def training_inputs(order, reader, workers):
    if not workers:
        for scene in order:
            yield scene, reader(scene, sequential=False)
        return

    pending = deque()
    remaining = iter(order)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='v4-target-read') as pool:
        for scene in remaining:
            pending.append((scene, pool.submit(reader, scene, sequential=True)))
            if len(pending) == workers:
                break
        while pending:
            scene, future = pending.popleft()
            data = future.result()
            del future
            next_scene = next(remaining, None)
            if next_scene is not None:
                pending.append((next_scene, pool.submit(reader, next_scene, sequential=True)))
            # Forward passes and optimizer updates still follow the original order.
            yield scene, data
            del data


def backward_shard(model, point, inverse, data, ids, rng, semantic_samples, geometry_share=0.,
                   use_adaptive=False, disagreement_strength=0., visual_rank_weight=0.,
                   audit_sources=False):
    selected = sample(np.arange(len(ids)), semantic_samples, rng)
    voxels, restored = torch.unique(inverse[tensor(selected)], sorted=True, return_inverse=True)
    encoded = model.encode(point)
    student = normalize(model.project(encoded[voxels]), dim=1)[restored]
    sampled_ids = ids[selected]
    teacher = normalize(tensor(data['f3d'][sampled_ids]).float(), dim=1)
    if geometry_share:
        teacher, stats = teacher_with_surface_context(teacher, encoded, inverse, data, ids,
                                                       selected, geometry_share)
        data['geometry_stats'].append(stats)
    errors = 1 - (student * teacher).sum(1)
    # Uniformly sampled points estimate their shard's full weighted sum. Each
    # shard uses the same scene denominator, including after an OOM retry.
    weight = tensor(data['point_weight'][sampled_ids])
    auxiliary = 0.
    sampling_scale = len(ids) / len(selected)
    rank = 0.
    if visual_rank_weight:
        rank, counts = visual_rank_loss(student, teacher, tensor(data['confidence'][sampled_ids]),
                                        tensor(data['propagated'][sampled_ids]), weight)
        rank = rank * (sampling_scale / data['weight_total'])
        data['visual_rank_stats'].append(torch.cat((rank.detach().reshape(1), counts)))
    if 'robust_stats' in data:
        sources = tensor(data['propagated'][sampled_ids].astype(np.int64))
        raw, weight, stats = robust_supervision(model, encoded[voxels], restored, teacher,
                                                 weight, sources, use_adaptive)
        data['robust_stats'].append(stats * sampling_scale)
        auxiliary = raw / len(data['coord'])
    if disagreement_strength:
        sources = tensor(data['propagated'][sampled_ids].astype(np.int64))
        if audit_sources:
            seed_parts = (*data['disagreement_seed'], int(ids[0]), int(sampled_ids[0]))
            seed = int(np.random.SeedSequence(seed_parts).generate_state(1, dtype=np.uint64)[0])
        else:
            seed = int(data['scene_seed']+1000003*ids[0]+sampled_ids[0])
        weight, shift = confident_disagreement(model, encoded[voxels], restored, teacher,
                                               tensor(data['confidence'][sampled_ids]), weight,
                                               sources, seed, disagreement_strength, audit_sources)
        audit_scale = sampling_scale / data['weight_total'] if audit_sources else sampling_scale
        data['disagreement_stats'].append(shift * audit_scale)
    semantic = (errors * weight).sum() / data['weight_total'] * sampling_scale
    loss = semantic + auxiliary * sampling_scale + visual_rank_weight * rank
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite V4 point distillation loss')
    loss.backward()
    value = float(loss.detach())
    if 'rgb_consistency_stats' in data:
        reference = student.detach()
        del encoded, student, teacher, errors, loss, semantic
        consistency = backward_rgb_consistency(model, inverse, voxels, restored, data, ids,
                                               sampled_ids, reference, sampling_scale / data['weight_total'])
        data['rgb_consistency_stats'].append(consistency)
        value += consistency
    return value


def train_scene(model, optimizer, data, budget, thermal, scene_seed, backward):
    all_ids = np.arange(len(data['coord']))
    data['scene_seed'] = scene_seed
    for _ in range(12):
        rng = np.random.default_rng(scene_seed)
        pending = deque([all_ids])
        for key in ('geometry_stats', 'robust_stats', 'disagreement_stats', 'visual_rank_stats',
                    'rgb_consistency_stats'):
            if key in data:
                data[key].clear()
        optimizer.zero_grad(set_to_none=True)
        loss = peak_mib = 0.
        max_voxels = 0
        split = False
        while pending:
            ids = pending.popleft()
            thermal.check()
            torch.cuda.reset_peak_memory_stats()
            voxels = len(ids)
            point = inverse = None
            try:
                point, inverse = point_input(data, ids)
                voxels = len(point.feat)
                if voxels > budget.limit and len(ids) > 2:
                    left, right = partition(ids, data['coord'])
                    pending.extendleft((right, left))
                    split = True
                    continue
                loss += backward(model, point, inverse, data, ids, rng)
            except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
                if not is_cuda_oom(error):
                    raise
                budget.oom(voxels)
                print(f'CUDA OOM at {voxels} voxels. Retrying scene with {budget.limit}.', flush=True)
                break
            finally:
                del point, inverse
            peak_mib = max(peak_mib, torch.cuda.max_memory_allocated() / MIB)
            max_voxels = max(max_voxels, voxels)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5., error_if_nonfinite=True)
            optimizer.step()
            if 'robust_stats' in data:
                model.update_robust_center(data['robust_stats'])
            peak_mib = max(peak_mib, torch.cuda.max_memory_allocated() / MIB)
            budget.update(max_voxels, peak_mib, split)
            return loss, peak_mib
        optimizer.zero_grad(set_to_none=True)
        cleanup()
    raise RuntimeError('Cannot fit scene using adaptive voxel sharding')


class ValidationScenes:
    def __init__(self, root, scene_ids):
        self.paths = {scene: root / f'{scene}.npz' for scene in scene_ids}
        missing = [str(path) for path in self.paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f'Missing {len(missing)} validation inputs, first: {missing[0]}')

    def items(self):
        for scene, path in self.paths.items():
            yield scene, load_scene(path, False)

    def __len__(self):
        return len(self.paths)


def initialize_student(weights, random_init, student_type):
    # Both backbone initialization paths leave the same CPU RNG for the head.
    with torch.random.fork_rng(devices=[]):
        if random_init:
            from point_transformer_v3 import PointTransformerV3

            backbone = PointTransformerV3.from_preset('sonata')
            backbone.precision = 'bf16'
        else:
            backbone = load_backbone(weights, 'bf16')
    return student_type(backbone).cuda()


def load_lr_schedule(path):
    if not path.is_file():
        return None
    schedule = json.loads(path.read_text())
    if schedule.get('type') == 'cosine_restarts':
        first, period, rise = (schedule[key] for key in ('first_epoch', 'cycle_epochs', 'rise_epochs'))
        floor, initial, decay = (schedule[key] for key in ('min_ratio', 'start_ratio', 'peak_decay'))
        if (not all(type(value) is int for value in (first, period, rise))
                or first < 1 or not 2 <= rise < period or not 0 < floor <= initial <= 1
                or not 0 < decay <= 1):
            raise ValueError(f'Invalid cosine restart schedule in {path}')
        return schedule
    first, last, floor = (schedule[key] for key in ('first_epoch', 'last_epoch', 'min_ratio'))
    if type(first) is not int or type(last) is not int or not 1 <= first < last or not 0 <= floor <= 1:
        raise ValueError(f'Invalid learning-rate schedule in {path}')
    if schedule.get('type') == 'polynomial':
        power = schedule['power']
        if not math.isfinite(power) or power <= 0:
            raise ValueError(f'Invalid polynomial learning-rate power in {path}')
    return schedule


def learning_rate_factor(epoch, schedule):
    if schedule.get('type') == 'cosine_restarts':
        period, rise = schedule['cycle_epochs'], schedule['rise_epochs']
        cycle, position = divmod(max(0, epoch - schedule['first_epoch']), period)
        floor = schedule['min_ratio']
        peak = floor + (1 - floor) * schedule['peak_decay'] ** cycle
        if position < rise:
            start = schedule['start_ratio'] if cycle == 0 else floor
            progress = position / (rise - 1)
            return start + (peak - start) * (1 - math.cos(math.pi * progress)) / 2.
        progress = (position - rise + 1) / (period - rise)
        return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2.
    first, last, floor = (schedule[key] for key in ('first_epoch', 'last_epoch', 'min_ratio'))
    progress = min(1., max(0., (epoch - first) / (last - first)))
    if schedule.get('type') == 'polynomial':
        return floor + (1. - floor) * (1. - progress) ** schedule['power']
    return floor + (1. - floor) * (1. + math.cos(math.pi * progress)) / 2.


def v5_learning_rate_factor(step, steps_per_epoch, epochs):
    warmup = V5_WARMUP_EPOCHS * steps_per_epoch
    if step < warmup:
        progress = step / max(1, warmup - 1)
        return V5_START_LR_RATIO + (1 - V5_START_LR_RATIO) * progress
    last = steps_per_epoch * epochs - 1
    progress = min(1., (step - warmup + 1) / (last - warmup + 1))
    return V5_MIN_LR_RATIO + (1 - V5_MIN_LR_RATIO) * (1 + math.cos(math.pi * progress)) / 2.


def v5_nominal_rates(step, steps_per_epoch, decay_epochs, base_rates, extension):
    if extension is not None and step >= extension[0]:
        first, steps, anchor_rates = extension
        weight = (1 + math.cos(math.pi * (step - first) / max(1, steps - 1))) / 2
        return [base * V5_MIN_LR_RATIO + (anchor - base * V5_MIN_LR_RATIO) * weight
                for base, anchor in zip(base_rates, anchor_rates, strict=True)]
    factor = v5_learning_rate_factor(step, steps_per_epoch, decay_epochs)
    return [base * factor for base in base_rates]


def v5_pulse_rates(step, first, peak, last, start_rates, peak_rates, end_rates):
    if step <= peak:
        left, right = start_rates, peak_rates
        progress = (step - first) / (peak - first)
    else:
        left, right = peak_rates, end_rates
        progress = (step - peak) / (last - peak)
    weight = (1 - math.cos(math.pi * progress)) / 2
    return [a + (b - a) * weight for a, b in zip(left, right, strict=True)]


class RecordedV5Rates:
    """Replay the completed control's optimizer-step schedule for an ablation."""

    names = ('backbone', 'semantic_head')

    def __init__(self, reference, epochs, train):
        self.reference = reference.resolve()
        self.settings = json.loads((reference / 'settings.json').read_text())
        if list(train) != self.settings['train']:
            raise ValueError('V5 replay requires the same ordered training split')
        self.steps = len(train)
        def report(epoch):
            return json.loads((reference / f'train-epoch-{epoch:04d}.json').read_text())

        reports = [report(e) for e in range(1, epochs + 1)]
        self.base = [self.settings['backbone_lr'], self.settings['head_lr']]
        self.decay = self.settings['training_schedule']['epochs']
        extension = self.settings['cosine_extension']
        anchor = extension['after_epoch']
        anchor_rates = [report(anchor)['learning_rates'][name] for name in self.names]
        self.extension = (anchor * self.steps, (extension['end_epoch'] - anchor) * self.steps, anchor_rates)
        plans = [json.loads(path.read_text()) for path in sorted(reference.glob('v5-lr-pulse*.json'))]
        self.pulses = []
        for plan in sorted(plans, key=lambda x: x['after_epoch']):
            after = plan['after_epoch']
            first, peak = after * self.steps, (after + plan['rise_epochs']) * self.steps - 1
            last = (after + plan['duration_epochs']) * self.steps - 1
            initial = [report(after)['learning_rates'][name] for name in self.names]
            top = [plan['peak_lr'][name] for name in self.names]
            self.pulses.append((first, peak, last, initial, top, self.nominal(last)))
        self.cycles = json.loads((reference / 'v5-lr-cycles.json').read_text())
        self.cycle_first = self.cycles['after_epoch'] * self.steps
        self.cycle_steps = self.cycles['cycle_epochs'] * self.steps
        self.cycle_peak = self.cycles['rise_epochs'] * self.steps - 1
        self.cycle_floor = self.nominal(self.cycle_first - 1)
        self.cycle_top = [self.cycles['peak_lr'][name] for name in self.names]
        for e, row in enumerate(reports, 1):
            if row['optimizer_steps'] != e * self.steps:
                raise ValueError(f'V5 epoch {e} has a different optimizer step count')
            for field, step in (('initial_learning_rates', (e - 1) * self.steps),
                                ('learning_rates', e * self.steps - 1)):
                measured = [row[field][name] for name in self.names]
                np.testing.assert_allclose(self(step), measured, rtol=1e-10, atol=0,
                                           err_msg=f'V5 LR replay mismatch at epoch {e}, field {field}')
        self.record = dict(reference=str(self.reference), epochs=epochs, steps_per_epoch=self.steps,
                           pulse_start_epochs=[p['after_epoch'] for p in plans],
                           cycles_start_epoch=self.cycles['after_epoch'],
                           rates_sha256=sha256(json.dumps([self.base, self.decay, self.extension, self.pulses,
                                                          self.cycles], sort_keys=True).encode()).hexdigest())

    def nominal(self, step):
        return v5_nominal_rates(step, self.steps, self.decay, self.base, self.extension)

    def __call__(self, step):
        if step >= self.cycle_first:
            position = (step - self.cycle_first) % self.cycle_steps
            return v5_pulse_rates(position, 0, self.cycle_peak, self.cycle_steps - 1,
                                  self.cycle_floor, self.cycle_top, self.cycle_floor)
        for pulse in self.pulses:
            if pulse[0] <= step <= pulse[2]:
                return v5_pulse_rates(step, *pulse)
        return self.nominal(step)


class ReliabilityLRCycles:
    """Start independent cosine cycles at a completed reliability checkpoint."""

    def __init__(self, plan, run, start, end, steps, names):
        after, period, rise = (plan[key] for key in ('after_epoch', 'cycle_epochs', 'rise_epochs'))
        if (not all(type(value) is int for value in (after, period, rise))
                or not 0 < after <= start < end or not 1 <= rise < period):
            raise ValueError('Invalid reliability learning-rate cycle or missing anchor checkpoint')
        anchor = json.loads((run / f'train-epoch-{after:04d}.json').read_text())
        if anchor['epoch'] != after or anchor['optimizer_steps'] != after * steps:
            raise ValueError('Learning-rate cycle anchor must contain a complete epoch')
        self.names = names
        self.after = after
        self.first = after * steps
        self.period = period * steps
        self.peak_step = rise * steps - 1
        self.last_step = self.period - 1
        self.initial = [anchor['learning_rates'][name] for name in names]
        self.peak = [plan['peak_lr'][name] for name in names]
        self.floor = [plan['floor_lr'][name] for name in names]
        if (not self.peak_step or self.peak_step >= self.last_step
                or not all(math.isfinite(top) and 0 < low and current < top
                           and (low <= current or math.isclose(low, current, rel_tol=1e-12))
                           for low, current, top in zip(self.floor, self.initial, self.peak, strict=True))):
            raise ValueError('Cycle floor and peak must bracket the saved anchor learning rate')
        self.record = dict(plan, anchor_lr=dict(zip(names, self.initial, strict=True)))

    def __call__(self, step):
        cycle, position = divmod(step - self.first, self.period)
        start = self.initial if cycle == 0 else self.floor
        return v5_pulse_rates(position, 0, self.peak_step, self.last_step, start, self.peak, self.floor)

    def status(self, step):
        cycle, position = divmod(step - self.first, self.period)
        phase = {self.peak_step: 'peak', self.last_step: 'floor'}.get(
            position, 'rising' if position < self.peak_step else 'decay')
        return dict(cycle=cycle + 1, phase=phase, after_epoch=self.after,
                    position=position + 1, total_steps=self.period)


def load_reliability_lr_cycles(run, start, end, steps, names):
    paths = sorted(run.glob('reliability-lr-cycles-*.json'))
    original = run / 'reliability-lr-cycles.json'
    if original.is_file():
        paths.insert(0, original)
    available = {}
    for path in paths:
        plan = json.loads(path.read_text())
        after = plan['after_epoch']
        if type(after) is not int or not 0 < after < end:
            raise ValueError(f'Invalid checkpoint anchor in {path}')
        if after in available:
            raise ValueError(f'Multiple learning-rate plans for epoch {after}')
        available[after] = plan, path
    eligible = [after for after in available if after <= start]
    if not eligible or start == end:
        return None
    plan, path = available[max(eligible)]
    cycles = ReliabilityLRCycles(plan, run, start, end, steps, names)
    cycles.record['source'] = path.name
    return cycles


def load_v5_lr_cycles(path, args, v5):
    if not path.is_file():
        return None
    if not v5 or args.extend_cosine_after is None or args.stop_after_epoch is not None:
        raise ValueError('V5 learning-rate cycles require an unrestricted V5 cosine extension')
    plan = json.loads(path.read_text())
    after, period, rise, count = (plan[key] for key in ('after_epoch', 'cycle_epochs', 'rise_epochs', 'cycles'))
    if (not all(type(value) is int for value in (after, period, rise, count))
            or after != args.epochs or count < 1 or not 1 <= rise < period):
        raise ValueError('Invalid V5 learning-rate cycle configuration')
    return plan


def v5_disagreement_strength(epoch, warmup):
    progress = min(1., max(0., (epoch - warmup) / V5_ADAPTIVE_RAMP_EPOCHS))
    return ADAPTIVE_MAX_STRENGTH * progress


def quarter_turn(data, turns, mirror):
    if not turns and not mirror:
        return data
    transformed = dict(data)
    for key in ('coord', 'normal'):
        original = data[key]
        x = -original[:, 0] if mirror else original[:, 0]
        y = original[:, 1]
        new = original.copy()
        if turns == 0:
            new[:, 0] = x
        elif turns == 1:
            new[:, 0], new[:, 1] = -y, x
        elif turns == 2:
            new[:, 0], new[:, 1] = -x, -y
        else:
            new[:, 0], new[:, 1] = y, -x
        transformed[key] = new
    return transformed


def scene_orientation(seed, mode):
    if mode == 'none':
        return 0, False
    # Keep the original training randomness independent of this augmentation.
    rng = np.random.default_rng([seed, 77657] if isinstance(seed, int) else seed)
    if mode in ('continuous_yaw_mirror', 'mirror_only'):
        # Consume the same draws so the rotation ablation keeps each scene's reflection.
        angle = float(rng.uniform(-math.pi, math.pi)) if rng.random() < .5 else 0.
        mirror = rng.random() < .5
        return angle if mode == 'continuous_yaw_mirror' else 0., mirror
    angles = 8 if mode == 'yaw45_mirror' else 4
    turns = 0 if rng.random() < .5 else int(rng.integers(1, angles))
    mirror = mode in ('yaw_mirror', 'yaw45_mirror') and rng.random() < .5
    return turns, mirror


def rotate_scene(data, turns, mirror, angles):
    if angles is None:
        if not turns:
            return quarter_turn(data, 0, mirror)
        return rotate_xy(data, turns, mirror, flip_after=True)
    if angles == 4:
        return quarter_turn(data, turns, mirror)
    if turns % 2 == 0:
        return quarter_turn(data, turns // 2, mirror)
    return rotate_xy(data, turns * math.pi / 4, mirror)


def rotate_xy(data, angle, mirror, *, flip_after=False):
    cosine, sine = math.cos(angle), math.sin(angle)
    transformed = dict(data)
    for key in ('coord', 'normal'):
        original = data[key]
        x = -original[:, 0] if mirror and not flip_after else original[:, 0]
        y = original[:, 1]
        new = original.copy()
        new[:, 0] = cosine * x - sine * y
        new[:, 1] = sine * x + cosine * y
        if mirror and flip_after:
            new[:, 0] *= -1
        transformed[key] = new
    return transformed


def checkpoint_digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * MIB), b''):
            digest.update(block)
    return digest.hexdigest()


def validation_due(epoch, end_epoch, checkpoint_interval, evaluation_interval):
    if evaluation_interval is not None:
        return epoch % evaluation_interval == 0
    return epoch % checkpoint_interval == 0 or epoch == end_epoch


def run(args):
    v5 = args.target_recipe == V5_TARGET_RECIPE
    end_epoch = args.stop_after_epoch or args.epochs
    cycles = load_v5_lr_cycles(args.out / 'v5-lr-cycles.json', args, v5)
    if cycles is not None:
        end_epoch += cycles['cycle_epochs'] * cycles['cycles']
    official = split_lists()
    plan = json.loads(args.plan.read_text()) if args.plan else official
    train, val = plan['train'], plan['val']
    for name, scenes in (('train', train), ('val', val)):
        if not scenes or len(scenes) != len(set(scenes)) or not set(scenes) <= set(official[name]):
            raise ValueError(f'Expected unique official {name} scenes')
    controlled_loss = args.v6_confidence_ablation or args.reliability_consistency
    replay_epochs = args.epochs if args.reliability_consistency else end_epoch
    rates = RecordedV5Rates(args.v5_reference_run, replay_epochs, train) if args.v5_reference_run else None
    if args.wait_for_export:
        wait_for_teacher(args, train)
    missing = [s for s in train if not all((args.targets / s / name).is_file()
              for name in ('ready.json', 'new-f3d.npy', 'new-meta.npz'))]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} V4 training targets, first: {missing[0]}')
    if args.target_recipe:
        for scene in train:
            metadata = json.loads((args.targets / scene / 'ready.json').read_bytes())
            if metadata.get('scene') != scene or metadata.get('recipe') != args.target_recipe:
                raise ValueError(f'{scene}: expected target recipe {args.target_recipe}')
            if args.target_recipe == V5_TARGET_RECIPE and not args.v6_confidence_ablation and not (
                    args.targets / scene / 'confidence.npy').is_file():
                raise FileNotFoundError(f'{scene}: missing V5 point confidence')

    validation_names = json.loads(args.validation_manifest.read_text())['scenes'] if args.validation_manifest else val
    if (not validation_names or len(validation_names) != len(set(validation_names))
            or not set(validation_names) <= set(val)):
        raise ValueError('Validation manifest must contain unique official val scenes from the training plan')
    validation = ValidationScenes(args.inputs / 'validation', validation_names)
    boundaries = None
    if args.validation_boundaries:
        boundaries = {}
        for scene in validation_names:
            with np.load(args.validation_boundaries / f'{scene}.npz', allow_pickle=False) as archive:
                boundaries[scene] = {n: archive[n] for n in ('20', '200')}
    with np.load(args.inputs / 'inputs/joint-projection.npz', allow_pickle=False) as archive:
        queries = tensor(archive['query']).float()
    banks = {'20': queries[:20], '200': queries[20:]}
    subsets = {n: {'all': np.ones(int(n), bool)} for n in banks}
    with np.load(args.inputs / 'inputs/eval-text-banks.npz', allow_pickle=False) as archive:
        subsets['200'].update({name: archive[name] for name in ('head', 'common', 'tail')})

    pretrained_sha256 = None
    if args.head_only_checkpoints or args.warm_start:
        from point_transformer_v3.presets import SONATA_WEIGHTS
        pretrained_sha256 = SONATA_WEIGHTS.sha256
    backbone_sha256 = pretrained_sha256 if args.head_only_checkpoints else None
    store = CheckpointStore(args.checkpoints, args.checkpoint_location, backbone_sha256)
    settings = dict(train=train, val=val, targets=str(args.targets.resolve()),
                    inputs=str(args.inputs.resolve()),
                    weights=None if args.random_init else str(args.weights.resolve()),
                    seed=args.seed, voxel_budget=args.voxels, semantic_samples=args.semantic_samples,
                    propagation_share=args.propagation_share, interval=args.interval,
                    backbone_lr=args.backbone_lr, head_lr=args.head_lr)
    if args.weighting != 'source_confidence' or args.freeze_backbone or args.geometry_share or args.target_recipe:
        settings.update(weighting=args.weighting, freeze_backbone=args.freeze_backbone,
                        geometry_share=args.geometry_share, target_recipe=args.target_recipe)
    if args.robust_head != 'off':
        settings.update(robust_head=args.robust_head, adaptive_warmup=args.adaptive_warmup)
    if args.confident_disagreement:
        settings.update(confident_disagreement=True, adaptive_warmup=args.adaptive_warmup)
    if args.visual_rank_weight:
        settings['visual_rank_weight'] = args.visual_rank_weight
    if args.validation_boundaries:
        settings['validation_boundaries'] = str(args.validation_boundaries.resolve())
    if args.validation_manifest:
        settings['validation_scenes'] = validation_names
    validation_output = args.validation_output or args.out
    if args.validation_output:
        settings['validation_output'] = str(validation_output.resolve())
    if backbone_sha256 is not None:
        settings.update(checkpoint_format='head-only', frozen_backbone_sha256=backbone_sha256)
    if args.tune_last_stage:
        settings.update(tune_last_stage=True, last_stage_lr=args.last_stage_lr)
    if args.warm_start:
        settings.update(warm_start=str(args.warm_start.resolve()),
                        warm_start_sha256=sha256(args.warm_start.read_bytes()).hexdigest())
    if args.resume_from:
        settings.update(resume_from=str(args.resume_from.resolve()),
                        resume_from_sha256=checkpoint_digest(args.resume_from),
                        orientation=args.orientation)
    elif args.orientation != 'none':
        settings['orientation'] = args.orientation
    if v5:
        settings.update(
            training_schedule=dict(epochs=args.lr_decay_epochs or args.epochs, unit='optimizer_step',
                                   warmup_epochs=V5_WARMUP_EPOCHS, warmup_start_ratio=V5_START_LR_RATIO,
                                   minimum_ratio=V5_MIN_LR_RATIO, decay='cosine'),
            student_adaptation=dict(warmup_epochs=args.adaptive_warmup,
                                    ramp_epochs=V5_ADAPTIVE_RAMP_EPOCHS,
                                    strength=ADAPTIVE_MAX_STRENGTH,
                                    passes=4, channel_dropout=.20),
            random_streams='seedsequence-global-epoch-scene-stream',
            optimizer=dict(name='AdamW', betas=[.9, .999], eps=1e-8,
                           weight_decay=.01, gradient_clip_norm=5.),
        )
    if args.extend_cosine_after:
        settings['cosine_extension'] = dict(after_epoch=args.extend_cosine_after, end_epoch=args.epochs)
    if rates is not None:
        keys = ('train', 'val', 'targets', 'inputs', 'weights', 'seed', 'voxel_budget', 'semantic_samples',
                'propagation_share', 'backbone_lr', 'head_lr', 'freeze_backbone', 'geometry_share',
                'target_recipe', 'orientation', 'training_schedule', 'random_streams', 'optimizer')
        if args.v6_confidence_ablation:
            keys += ('interval',)
        for key in keys:
            if settings[key] != rates.settings[key]:
                raise ValueError(f'Confidence ablation must match the V5 control for {key}')
        settings['learning_rate_replay'] = rates.record
    if controlled_loss:
        settings['student_adaptation'] = dict(enabled=False)
    if args.reliability_consistency:
        settings.update(loss_ablation='reliability_weighted_distillation_with_same_point_rgb_consistency',
                        reliability_consistency=dict(confidence_knots=[LOW_CONFIDENCE, HIGH_CONFIDENCE],
                            distillation_floor=MINIMUM_DISTILLATION, strength=CONSISTENCY_STRENGTH,
                            rgb_gain_range=list(RGB_GAIN_RANGE), rgb_bias_range=list(RGB_BIAS_RANGE)))
    elif args.v6_confidence_ablation:
        settings['loss_ablation'] = 'source_equal_without_point_confidence_or_student_adaptation'
    settings_path = args.out / 'settings.json'
    storage = [[str(path), bytes_reserved // GIB] for path, bytes_reserved in store.locations]
    if settings_path.exists():
        previous = json.loads(settings_path.read_text())
        saved_settings = {key: previous.get(key) for key in settings}
        if args.reliability_consistency:
            saved_settings['interval'] = settings['interval']
            if ('validation_output' not in previous and args.validation_manifest
                    and validation_output.resolve() != args.out.resolve()):
                for key in ('validation_output', 'validation_scenes'):
                    saved_settings[key] = settings[key]
        if args.extend_cosine_after and 'cosine_extension' not in previous:
            latest = store.existing()
            if not latest or latest[-1].stem != f'epoch-{args.extend_cosine_after:04d}':
                raise ValueError('Cosine extension must start at the latest saved checkpoint')
            saved_settings['cosine_extension'] = settings['cosine_extension']
        if previous.get('cosine_extension') and not args.extend_cosine_after:
            raise ValueError('Resume with the recorded cosine extension')
        if (saved_settings != settings or ('validation_output' in previous and not args.validation_output)
                or previous.get('checkpoints') != str(store.index)
                or previous.get('checkpoint_locations', []) != storage):
            raise ValueError('V4 training settings differ from the saved run')
    elif store.existing() or any(next(root.glob('epoch-*.pth'), None) for root, _ in store.locations):
        raise ValueError('Checkpoint directory already belongs to another run')
    store.initialize()
    checkpoints = store.existing()
    save_json(settings_path, dict(settings, epochs=end_epoch,
                                  checkpoints=str(store.index), checkpoint_locations=storage,
                                  evaluation_interval=args.eval_interval or args.interval))

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    student_type = Student if args.robust_head == 'off' else RobustStudent
    model = initialize_student(args.weights, args.random_init, student_type)
    group_names = ['semantic_head']
    groups = [dict(params=model.semantic.parameters(), lr=settings['head_lr'])]
    if args.robust_head != 'off':
        group_names.append('robust_head')
        groups.append(dict(params=model.robust.parameters(), lr=settings['head_lr']))
    fixed_backbone_mode = args.freeze_backbone or args.tune_last_stage
    if fixed_backbone_mode:
        model.backbone.requires_grad_(False).eval()
    else:
        group_names.insert(0, 'backbone')
        groups.insert(0, dict(params=model.backbone.parameters(), lr=settings['backbone_lr']))
    base_rates = [group['lr'] for group in groups]
    optimizer = torch.optim.AdamW(groups, betas=(.9, .999), eps=1e-8, weight_decay=.01, foreach=False)
    start = 0
    if args.resume_from and not checkpoints:
        start = activate_state(args.resume_from, model, optimizer)
    if args.warm_start and not checkpoints:
        start = activate_state(args.warm_start, model, optimizer, backbone_sha256=pretrained_sha256)
    if args.tune_last_stage:
        # Use the same serialization and stochastic-depth behavior as the frozen control.
        last_stage = model.backbone.enc[-1].requires_grad_(True)
        optimizer.add_param_group(dict(params=last_stage.parameters(), lr=args.last_stage_lr))
        group_names.append('last_stage')
        base_rates.append(args.last_stage_lr)
    if checkpoints:
        start = activate_state(checkpoints[-1], model, optimizer, backbone_sha256=backbone_sha256)
    if start > end_epoch:
        raise ValueError('Requested training end precedes the latest checkpoint')
    lr_schedule = load_lr_schedule(args.out / 'lr-schedule.json')
    if v5 and lr_schedule is not None:
        raise ValueError('V5 uses the optimizer-step schedule stored in settings.json')
    if v5 and start:
        progress_file = args.out / f'train-epoch-{start:04d}.json'
        progress = json.loads(progress_file.read_text())
        if progress.get('optimizer_steps') != start * len(train):
            raise ValueError('V5 checkpoint and optimizer step log disagree')
    reliability_cycles = None
    if args.reliability_consistency:
        reliability_cycles = load_reliability_lr_cycles(args.out, start, end_epoch, len(train), group_names)
    extension = None
    if args.extend_cosine_after:
        anchor = json.loads((args.out / f'train-epoch-{args.extend_cosine_after:04d}.json').read_text())
        anchor_rates = [anchor['learning_rates'][name] for name in group_names]
        extension_first_step = args.extend_cosine_after * len(train)
        extension_steps = (args.epochs - args.extend_cosine_after) * len(train)
        extension = (extension_first_step, extension_steps, anchor_rates)
    pulse_config = None
    pulse = None
    if cycles is not None:
        cycle_first_step = cycles['after_epoch'] * len(train)
        cycle_steps = cycles['cycle_epochs'] * len(train)
        cycle_peak_step = cycles['rise_epochs'] * len(train) - 1
        cycle_floor_rates = v5_nominal_rates(cycle_first_step - 1, len(train),
                                            args.lr_decay_epochs or args.epochs, base_rates, extension)
        cycle_peak_rates = [cycles['peak_lr'][name] for name in group_names]
        if not all(math.isfinite(peak) and floor < peak <= base for peak, floor, base
                   in zip(cycle_peak_rates, cycle_floor_rates, base_rates, strict=True)):
            raise ValueError('Invalid V5 cycle peak learning rates')
    pulse_path = args.out / 'v5-lr-pulse.json'
    decay_epochs = args.lr_decay_epochs or args.epochs
    if pulse_path.is_file():
        if not v5 or extension is None:
            raise ValueError('V5 learning-rate pulse requires a V5 cosine extension')
        pulse_config = json.loads(pulse_path.read_text())
        after, rise, duration = (pulse_config[k] for k in ('after_epoch', 'rise_epochs', 'duration_epochs'))
        if (not all(type(x) is int for x in (after, rise, duration))
                or not args.extend_cosine_after <= after <= start
                or not 1 <= rise < duration or after + duration > args.epochs):
            raise ValueError('Invalid learning-rate pulse interval or missing initiating checkpoint')
        first = after * len(train)
        peak = (after + rise) * len(train) - 1
        last = (after + duration) * len(train) - 1
        record = json.loads((args.out / f'train-epoch-{after:04d}.json').read_text())
        if record.get('optimizer_steps') != first:
            raise ValueError('Learning-rate pulse does not match its initiating epoch')
        start_rates = [record['learning_rates'][name] for name in group_names]
        end_rates = v5_nominal_rates(last, len(train), decay_epochs, base_rates, extension)
        peak_rates = [pulse_config['peak_lr'][name] for name in group_names]
        if not all(math.isfinite(top) and max(a, b) < top <= base for top, a, b, base
                   in zip(peak_rates, start_rates, end_rates, base_rates, strict=True)):
            raise ValueError('Invalid peak learning rates')
        pulse = (first, peak, last, start_rates, peak_rates, end_rates)
    thermal = ThermalGuard()
    resume_budget = args.voxels
    resume_log = args.out / f'train-epoch-{start:04d}.json'
    if (lr_schedule or v5) and start and resume_log.is_file():
        resume_budget = json.loads(resume_log.read_text()).get('voxel_limit', resume_budget)
    budget = AdaptiveBudget(resume_budget)
    indices = {name: i for i, name in enumerate(train)}
    io_workers = args.io_workers
    if io_workers is None:
        io_workers = 4 if args.freeze_backbone and args.wait_for_export else 0
    index = args.f3d_index
    if index is None and args.wait_for_export:
        default_index = args.wait_for_export.with_name(f'{args.wait_for_export.name}-f3d-index')
        if (default_index / 'scenes').is_dir():
            index = default_index
    index = index / 'scenes' if index is not None else None
    print(json.dumps(dict(data_workers=io_workers,
                          target_read_mode='sequential prefetch' if io_workers else 'mmap',
                          f3d_index=str(index) if index is not None else None,
                          start_epoch=start, initialization='random' if args.random_init else 'sonata-pretrained',
                          lr_schedule=lr_schedule,
                          v5_lr_pulse=pulse_config,
                          v5_lr_cycles=cycles, v5_learning_rate_replay=rates.record if rates else None,
                          reliability_lr_cycles=reliability_cycles.record if reliability_cycles else None,
                          tunable_backbone_parameters=sum(
                              p.numel() for p in model.backbone.parameters() if p.requires_grad)
                          )), flush=True)

    def status(phase, epoch, **extra):
        save_json(args.out / 'status.json', dict(phase=phase, epoch=epoch,
                                                total_epochs=end_epoch, **extra))

    def validate(epoch):
        status('evaluation', epoch, validation_scenes=len(validation))
        evaluate(model, validation, banks, subsets, thermal, validation_output, epoch,
                 boundary_masks=boundaries)

    if (checkpoints and (args.eval_interval is None or validation_due(start, end_epoch, args.interval, args.eval_interval))
            and not (validation_output / f'eval-epoch-{start:04d}.json').is_file()):
        validate(start)
    continuous_orientation = args.orientation in ('continuous_yaw_mirror', 'mirror_only')
    for epoch in range(start + 1, end_epoch + 1):
        begin = time.monotonic()
        if lr_schedule is not None:
            factor = learning_rate_factor(epoch, lr_schedule)
            for group, base in zip(optimizer.param_groups, base_rates, strict=True):
                group['lr'] = base * factor
        learning_rates = {name: group['lr'] for name, group in
                          zip(group_names, optimizer.param_groups, strict=True)}
        model.train()
        if fixed_backbone_mode:
            model.backbone.eval()
        adaptive = args.robust_head == 'adaptive' and epoch > args.adaptive_warmup
        strength = 0.
        if args.confident_disagreement:
            if v5:
                strength = v5_disagreement_strength(epoch, args.adaptive_warmup)
            elif epoch > args.adaptive_warmup:
                strength = ADAPTIVE_MAX_STRENGTH
        disagreement = strength > 0.
        backward = partial(backward_shard, semantic_samples=args.semantic_samples,
                           geometry_share=args.geometry_share, use_adaptive=adaptive,
                           disagreement_strength=strength, visual_rank_weight=args.visual_rank_weight,
                           audit_sources=v5)
        losses = []
        consistency_losses = []
        angles = 8 if args.orientation == 'yaw45_mirror' else 4
        if continuous_orientation:
            angles = None
        orientation_counts = np.zeros((2 if angles is None else angles, 2), dtype=np.int64)
        auxiliary_losses = []
        rank_stats = []
        geometry_stats = []
        weight_shifts = []
        source_budgets = []
        lr_cycle_status = {}
        initial_learning_rates = None
        peak = 0.
        reader = partial(read_target, args.targets, propagation_share=args.propagation_share,
                         weighting=args.weighting, geometry_share=args.geometry_share,
                         robust=args.robust_head != 'off', disagreement=disagreement,
                         visual_rank=bool(args.visual_rank_weight), index=index,
                         ignore_confidence=args.v6_confidence_ablation,
                         reliability_consistency=args.reliability_consistency)
        order_seed = [args.seed, epoch, 0] if v5 else args.seed + epoch
        order = np.random.default_rng(order_seed).permutation(train)
        data_wait = 0.
        indexed_scenes = 0
        dense_fallbacks = []
        read_start = time.monotonic()
        for pos, (scene, data) in enumerate(training_inputs(order, reader, io_workers), 1):
            data_wait += time.monotonic() - read_start
            indexed_scenes += data['indexed_target']
            if index is not None and not data['indexed_target']:
                dense_fallbacks.append(scene)
            if v5:
                update = (epoch - 1) * len(train) + len(losses)
                if reliability_cycles and update >= reliability_cycles.first:
                    step_rates = reliability_cycles(update)
                    lr_cycle_status = {'learning_rate_cycle': reliability_cycles.status(update)}
                elif rates is not None:
                    step_rates = rates(update)
                elif cycles is not None and update >= cycle_first_step:
                    position = (update - cycle_first_step) % cycle_steps
                    step_rates = v5_pulse_rates(position, 0, cycle_peak_step, cycle_steps - 1,
                                                cycle_floor_rates, cycle_peak_rates, cycle_floor_rates)
                elif pulse is not None and pulse[0] <= update <= pulse[2]:
                    step_rates = v5_pulse_rates(update, *pulse)
                else:
                    step_rates = v5_nominal_rates(update, len(train), decay_epochs, base_rates, extension)
                for group, rate in zip(optimizer.param_groups, step_rates, strict=True):
                    group['lr'] = rate
                learning_rates = {name: group['lr'] for name, group in
                                  zip(group_names, optimizer.param_groups, strict=True)}
                if initial_learning_rates is None:
                    initial_learning_rates = learning_rates
                source_budgets.append(data['source_weight_budget'])
            status('training', epoch, scene=scene, step=pos, steps_per_epoch=len(train),
                   learning_rates=learning_rates, **lr_cycle_status)
            if v5:
                scene_key = [args.seed, epoch, indices[scene]]
                seed = [*scene_key, 1]
                orientation_seed = [*scene_key, 2]
                data['disagreement_seed'] = [*scene_key, 3]
            else:
                seed = args.seed + epoch * 1009 + indices[scene]
                orientation_seed = seed
            turns, mirror = scene_orientation(orientation_seed, args.orientation)
            rotation_bin = int(turns != 0.) if continuous_orientation else turns
            orientation_counts[rotation_bin, int(mirror)] += 1
            oriented = rotate_scene(data, turns, mirror, angles)
            if args.reliability_consistency:
                oriented['perturbed_color'] = perturb_rgb(oriented['color'], [*scene_key, 11])
            loss, peak_mib = train_scene(model, optimizer, oriented, budget, thermal, seed, backward)
            losses.append(loss)
            if args.reliability_consistency:
                consistency_losses.append(sum(oriented['rgb_consistency_stats']))
            del oriented
            peak = max(peak, peak_mib)
            if args.geometry_share:
                geometry_stats.extend(data['geometry_stats'])
            if args.robust_head != 'off':
                stats = np.sum(data['robust_stats'], axis=0)
                auxiliary_losses.append(float(stats[1].sum()) / len(data['coord']))
                weight_shifts.append(stats[2])
            if disagreement:
                weight_shifts.extend(data['disagreement_stats'])
            if args.visual_rank_weight:
                rank_stats.append(torch.stack(data['visual_rank_stats']).sum(0).cpu().tolist())
            if args.log_every and (pos % args.log_every == 0 or pos == len(order)):
                average = float(np.mean(losses[-args.log_every:]))
                row = dict(epoch=epoch, step=pos, loss=average, semantic_loss=average)
                if consistency_losses:
                    row['rgb_consistency_loss'] = float(np.mean(consistency_losses[-args.log_every:]))
                    row['semantic_loss'] -= row['rgb_consistency_loss']
                if v5:
                    row.update(learning_rates=learning_rates, optimizer_steps=update + 1,
                               adaptive_strength=strength)
                row.update(lr_cycle_status)
                if auxiliary_losses:
                    row['semantic_loss'] -= float(np.mean(auxiliary_losses[-args.log_every:]))
                if rank_stats:
                    row['visual_rank_loss_raw'] = float(np.mean(rank_stats[-args.log_every:], axis=0)[0])
                    row['visual_rank_loss'] = args.visual_rank_weight * row['visual_rank_loss_raw']
                    row['semantic_loss'] -= row['visual_rank_loss']
                print(json.dumps(row), flush=True)
            del data
            read_start = time.monotonic()
        mean = float(np.mean(losses))
        row = dict(epoch=epoch, loss=mean, semantic_loss=mean, peak_cuda_mib=peak,
                   input_wait_seconds=data_wait, data_workers=io_workers, indexed_scenes=indexed_scenes,
                   voxel_limit=budget.limit, cuda_oom_retries=budget.ooms,
                   learning_rates=learning_rates,
                   seconds=time.monotonic() - begin)
        row.update(lr_cycle_status)
        if consistency_losses:
            row['rgb_consistency_loss'] = float(np.mean(consistency_losses))
            row['semantic_loss'] -= row['rgb_consistency_loss']
        if args.orientation != 'none' or args.resume_from:
            row['orientation_counts'] = orientation_counts.tolist()
            if continuous_orientation:
                row['orientation_count_rows'] = ['no_rotation', 'continuous_rotation']
            row['scenes_seen'] = len(losses)
        if dense_fallbacks:
            row['dense_fallback_scenes'] = dense_fallbacks
        if args.robust_head != 'off':
            auxiliary = float(np.mean(auxiliary_losses))
            row.update(semantic_loss=mean-auxiliary, robust_loss=auxiliary,
                       adaptive_confidence_active=adaptive,
                       robust_center=[c if np.isfinite(c) else None for c in model.robust_center.tolist()])
        if args.confident_disagreement:
            row['confident_disagreement_active'] = disagreement
        if rank_stats:
            rank_sum, eligible, active = np.sum(rank_stats, axis=0)
            rank_mean = float(rank_sum / len(losses))
            rank_applied = args.visual_rank_weight * rank_mean
            row['semantic_loss'] -= rank_applied
            row.update(visual_rank_loss_raw=rank_mean, visual_rank_loss=rank_applied,
                       visual_rank_eligible=int(eligible), visual_rank_active=int(active))
        if v5:
            direct, propagated = np.sum(source_budgets, axis=0)
            row.update(optimizer_steps=epoch * len(train), initial_learning_rates=initial_learning_rates,
                       adaptive_strength=strength, base_direct_share=float(direct / (direct + propagated)),
                       base_propagated_share=float(propagated / (direct + propagated)),
                       relative_weight_shift=0.)
            if weight_shifts:
                shift, before, after = np.sum(weight_shifts, axis=0, dtype=np.float64)
                np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-8,
                                           err_msg='Student adaptation changed the sampled source budget')
                row['relative_weight_shift'] = float(shift.sum() / before.sum())
                for i, source in enumerate(('direct', 'propagated')):
                    if before[i] > 0:
                        row[f'{source}_relative_weight_shift'] = float(shift[i] / before[i])
                    row[f'{source}_sampled_share_before'] = float(before[i] / before.sum())
                    row[f'{source}_sampled_share_after'] = float(after[i] / after.sum())
        elif weight_shifts:
            shift, original = np.sum(weight_shifts, axis=0)
            row['relative_weight_shift'] = float(shift / original)
        if geometry_stats:
            total, changed, influence = np.sum(geometry_stats, axis=0)
            row.update(sampled_points=int(total), geometry_updated_points=int(changed),
                       geometry_mean_share=influence / max(1, changed))
        save_json(args.out / f'train-epoch-{epoch:04d}.json', row)
        print(json.dumps(row), flush=True)
        if epoch % args.interval == 0 or epoch == end_epoch:
            store.save(model, optimizer, epoch)
        if validation_due(epoch, end_epoch, args.interval, args.eval_interval):
            validate(epoch)
    status('completed', end_epoch, **thermal.summary())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--checkpoint-location', action='append', default=[], nargs=2,
                        metavar=('DIRECTORY', 'RESERVE_GIB'), help='Physical storage for checkpoints')
    parser.add_argument('--plan', type=Path, help='Explicit official train/val subset for a pilot')
    parser.add_argument('--wait-for-export', type=Path, help='Start only after the full teacher export is scored')
    parser.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    parser.add_argument('--validation-boundaries', type=Path)
    parser.add_argument('--validation-manifest', type=Path,
                        help='Evaluate the fixed official validation scenes listed in the manifest')
    parser.add_argument('--validation-output', type=Path,
                        help='Directory for validation reports when the evaluation protocol changes')
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--weights', type=Path, default=SONATA / 'inputs/sonata.pth')
    initialization.add_argument('--random-init', action='store_true',
                                help='Train the Sonata architecture from random initialization')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--stop-after-epoch', type=int, help='Stop at this epoch within the configured LR horizon')
    parser.add_argument('--lr-decay-epochs', type=int, help='V5 cosine horizon; hold the floor thereafter')
    parser.add_argument('--interval', type=int, default=5)
    parser.add_argument('--eval-interval', type=int, help='Evaluate every N epochs independently of checkpoint saves')
    parser.add_argument('--log-every', type=int, default=20, metavar='SCENES',
                        help='Log a rolling mean loss after this many scenes (0 disables step logging)')
    parser.add_argument('--seed', type=int, default=1463)
    parser.add_argument('--voxels', type=int, default=160000)
    parser.add_argument('--semantic-samples', type=int, default=SEMANTIC_SAMPLES)
    parser.add_argument('--io-workers', type=int,
                        help='Number of sequential prefetch readers; 0 reverts to memory mapping')
    parser.add_argument('--f3d-index', type=Path, help='Read an optional lossless V4 feature index')
    parser.add_argument('--propagation-share', type=float, default=.02)
    parser.add_argument('--weighting', choices=('source_equal', 'source_confidence'),
                        default='source_confidence')
    backbone = parser.add_mutually_exclusive_group()
    backbone.add_argument('--freeze-backbone', action='store_true')
    backbone.add_argument('--tune-last-stage', action='store_true',
                          help='Train the last Sonata encoder stage and the semantic head')
    parser.add_argument('--backbone-lr', type=float, default=2e-5)
    parser.add_argument('--head-lr', type=float, default=3e-4)
    parser.add_argument('--last-stage-lr', type=float, default=5e-6)
    parser.add_argument('--warm-start', type=Path,
                        help='Start a new run from a matching frozen-backbone head checkpoint')
    parser.add_argument('--resume-from', type=Path,
                        help='Initialize a new full-backbone run with model, optimizer and RNG from a full checkpoint')
    parser.add_argument('--orientation', choices=ORIENTATION_MODES,
                        help='Optional scene-wise training rotation and reflection about the vertical axis')
    parser.add_argument('--head-only-checkpoints', action='store_true',
                        help='Save trained head state and reference the pinned frozen Sonata checkpoint')
    parser.add_argument('--geometry-share', type=float, default=0.,
                        help='Maximum local donor contribution to a weak point target')
    parser.add_argument('--target-recipe', help='Require this recipe identifier in every target manifest')
    loss_control = parser.add_mutually_exclusive_group()
    loss_control.add_argument('--v6-confidence-ablation', action='store_true',
                        help='Keep V5 source budgets and use equal weights within each source')
    loss_control.add_argument('--reliability-consistency', action='store_true',
                        help='Use the validated low-confidence downweighting and same-point RGB consistency loss')
    parser.add_argument('--v5-reference-run', type=Path, help='Replay the recorded V5 learning-rate schedule')
    parser.add_argument('--robust-head', choices=('off', 'auxiliary', 'adaptive'), default='off')
    parser.add_argument('--confident-disagreement', action='store_true')
    parser.add_argument('--visual-rank-weight', type=float, default=0.,
                        help='Weight for a teacher-derived visual feature ranking margin')
    parser.add_argument('--adaptive-warmup', type=int)
    parser.add_argument('--extend-cosine-after', type=int, help='Continue from this V5 epoch LR down to the floor at --epochs')
    args = parser.parse_args()
    if args.stop_after_epoch is not None and not 0 < args.stop_after_epoch <= args.epochs:
        parser.error('--stop-after-epoch must be within --epochs')
    if args.extend_cosine_after is not None and not (args.target_recipe == V5_TARGET_RECIPE
            and 0 < args.extend_cosine_after < (args.lr_decay_epochs or args.epochs) <= args.epochs):
        parser.error('Invalid V5 cosine extension interval')
    v5 = args.target_recipe == V5_TARGET_RECIPE
    controlled_loss = args.v6_confidence_ablation or args.reliability_consistency
    if controlled_loss:
        if (not v5 or (args.v6_confidence_ablation and (args.v5_reference_run is None or args.resume_from))
                or (args.extend_cosine_after and args.v5_reference_run)
                or args.confident_disagreement or args.robust_head != 'off' or args.geometry_share
                or args.visual_rank_weight):
            parser.error('Controlled losses require V5 targets and exclude optional supervision variants; '
                         'the V6 ablation additionally requires recorded V5 rates')
        args.weighting = 'source_equal'
    elif args.v5_reference_run is not None:
        parser.error('--v5-reference-run requires a controlled loss variant')
    if args.adaptive_warmup is None:
        args.adaptive_warmup = 5 if v5 else 3
    if v5:
        args.confident_disagreement = not controlled_loss
        if (args.epochs <= V5_WARMUP_EPOCHS or args.random_init or args.freeze_backbone
                or args.tune_last_stage or args.warm_start
                or (not controlled_loss and args.weighting != 'source_confidence')):
            parser.error('V5 requires pretrained full-backbone fine-tuning and its confidence-weighted loss')
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.orientation is None:
        args.orientation = 'continuous_yaw_mirror' if args.target_recipe == V5_TARGET_RECIPE else 'none'
    if min(args.epochs, args.interval, args.voxels, args.semantic_samples) < 1:
        parser.error('Epochs, checkpoint interval, and batch limits must be positive')
    if args.eval_interval is not None and args.eval_interval < 1:
        parser.error('--eval-interval must be positive')
    if args.log_every < 0:
        parser.error('--log-every must be nonnegative')
    if args.io_workers is not None and args.io_workers < 0:
        parser.error('--io-workers must be nonnegative')
    if not 0 < args.propagation_share < 1:
        parser.error('--propagation-share must be between 0 and 1')
    if args.head_only_checkpoints and not args.freeze_backbone:
        parser.error('--head-only-checkpoints requires --freeze-backbone')
    rates = (args.backbone_lr, args.head_lr, args.last_stage_lr)
    if not all(np.isfinite(value) and value > 0 for value in rates):
        parser.error('Learning rates must be finite and positive')
    if args.random_init and (args.freeze_backbone or args.tune_last_stage or args.warm_start):
        parser.error('--random-init trains the full backbone and cannot use --warm-start')
    if args.warm_start and (not (args.freeze_backbone or args.tune_last_stage)
                            or args.robust_head != 'off'):
        parser.error('--warm-start requires a frozen or last-stage student with its original semantic head')
    if args.resume_from and (args.warm_start or args.freeze_backbone
                             or args.tune_last_stage or args.robust_head != 'off'):
        parser.error('--resume-from uses a matching full-backbone student and optimizer')
    if not 0 <= args.geometry_share <= 1 or (args.geometry_share and not args.freeze_backbone):
        parser.error('--geometry-share must be in [0, 1] and uses a frozen backbone')
    if not np.isfinite(args.visual_rank_weight) or args.visual_rank_weight < 0:
        parser.error('--visual-rank-weight must be finite and nonnegative')
    variants = sum((bool(args.geometry_share), args.robust_head != 'off', args.confident_disagreement))
    if args.adaptive_warmup < 0 or variants > 1:
        parser.error('Use a nonnegative warmup and enable one optional supervision variant at a time')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    try:
        run(args)
    except Exception as error:
        path = args.out / 'status.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        save_json(path, dict(state, phase='failed', error=str(error)))
        raise


if __name__ == '__main__':
    main()
