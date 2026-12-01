"""Paired V4 A-membership and scene ablation for direct ODISE:LSeg sums."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import torch
from torch.nn.functional import normalize

from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_A_pool_and_overlap import (
    CHUNK, DIRECT_SHARES, load_context, overlap_agreement, overlap_vectors, prototype_inputs,
    report_metrics, run,
)
from evaluate_v4_odise_point_and_surface import local_surface_graph, point_variants
from evaluate_v4_outside_A_semantics import apply_gray_completion
from evaluate_v4_point_or_b import choose_consensus
from evaluate_v4_A_prototype_pooling import point_sources
from evaluate_v4_selected_holdout import score_labels
from evaluate_v4_view_semantics import V3, V4, VOCABS, readout
from export_dense import load_frozen_model
from export_odise_cached_maskclip import visual_encoder
from prepare_v4_evidence_stream import capture
from sonata_full_data import ThermalGuard, save_json, split_lists
from sonata_teacher_readout import label_maps, train_ground_truth
from v4_outside_A_decay import RADIUS, WEIGHT_CAP, apply_A_decay
from v4_overlap_confidence import overlap_confidence


SEED = 'v4-A-direct-weights-50-60-confirmation-20261126'
COMPLETION_SEED = 'v4-compatible-fused-gray-end-to-end-20261126'
RULES = ('fixed', 'overlap_only', 'pooled_consensus')
ARMS = [f'{p}/{r}' for p in DIRECT_SHARES for r in RULES]
DEPLOY = [f'{p}/pooled_consensus' for p in DIRECT_SHARES]
A_POOLS = ('direct_odise50', 'unit_mean', 'core_soft', 'soft_m0.03_up2_down1')
INTERSECTION_POOL = 'soft_m0.03_up2_down1'
COMPLETED_DECAY = 'current_completed_with_decay'
INTERSECTION_ARMS = (
    'fixed_intersection', 'all_equal', 'one_winner', 'compatible_equal', 'compatible_cameras',
    'compatible_local', 'compatible_fused', 'half_pointwise',
)
GUARDED_INTERSECTIONS = {
    'equal_keep_conflict': ('compatible_equal', 'fixed_intersection'),
    'half_keep_conflict': ('half_pointwise', 'fixed_intersection'),
    'equal_win_conflict': ('compatible_equal', 'one_winner'),
}
HISTORY = (
    'v4-A-pooling-discovery-train12.json', 'v4-A-pooling-confirmation-train12.json',
    'v4-A-core-teacher-choice-independent8.json', 'v4-A-U-soft-grid-independent8.json',
)


def choose_scenes(cache, fresh_count):
    train = {s for s in split_lists()['train'] if (V3/'teacher-metrics/train'/f'{s}.json').is_file()
             and (V3/'geometry/train'/f'{s}.npz').is_file()}
    cached = sorted(x.parent.name for x in (cache/'evidence').glob('*/capture.json')
                    if x.parent.name in train and json.loads(x.read_bytes())['split'] == 'train')
    excluded = {s.split('_')[0] for s in cached}
    for name in HISTORY:
        path = V4/'teacher-metrics'/name
        if path.is_file():
            prior = json.loads(path.read_bytes())
            excluded.update(s.split('_')[0] for s in prior['scenes'])
    rooms = {}
    for scene in sorted(train, key=lambda s: sha256(f'{SEED}/{s}'.encode()).digest()):
        room = scene.split('_')[0]
        if room not in excluded:
            rooms.setdefault(room, scene)
        if len(rooms) == fresh_count:
            break
    if len(rooms) != fresh_count:
        raise ValueError('Insufficient held-out rooms')
    return dict(cached=cached, fresh=list(rooms.values()))


def scores(x):
    gt, predicted, hit, _ = np.moveaxis(x.reshape(-1, 4, x.shape[-1]), 1, 0)
    present = gt > 0
    classes = present.sum(1).clip(1)
    return 100*np.stack([np.divide(hit, denom, out=np.zeros_like(hit, dtype=float),
                                  where=present).sum(1)/classes
                         for denom in (gt+predicted-hit, gt)], axis=1)


def stage_pairs(rows, *, a_only=False, intersection=False, complete=False):
    rng = np.random.default_rng(426)
    samples = rng.integers(len(rows), size=(1500, len(rows)))
    comparisons = []
    for pool in DIRECT_SHARES:
        comparisons.extend([
            (f'{pool}/fixed', 'point_v4', 'A_memberships'),
            (f'{pool}/fixed', f'{pool}_point', 'A_memberships'),
            (f'{pool}/fixed', 'point_v4', 'single_A'),
            (f'{pool}/fixed', 'point_v4', 'all'),
            (f'{pool}/pooled_consensus', f'{pool}/fixed', 'all'),
            (f'{pool}/pooled_consensus', 'point_v4', 'all'),
            (f'{pool}/pooled_consensus+gray_replay', 'point_v4', 'all'),
            (f'{pool}/pooled_consensus+gray_replay', 'V3', 'all'),
        ])
    comparisons.extend([
        ('direct_odise60/fixed', 'direct_odise50/fixed', 'A_memberships'),
        ('direct_odise60/pooled_consensus+gray_replay', 'direct_odise50/pooled_consensus+gray_replay', 'all'),
    ])
    if a_only:
        comparisons = [
            (arm, ref, domain)
            for arm, ref in (
                ('core_soft', 'direct_odise50'), ('soft_m0.03_up2_down1', 'direct_odise50'),
                ('core_soft', 'unit_mean'), ('soft_m0.03_up2_down1', 'unit_mean'),
                ('unit_mean', 'direct_odise50'), ('unit_mean', 'point_v4'),
                ('soft_m0.03_up2_down1', 'point_v4'),
            )
            for domain in ('A_memberships', 'single_A_memberships')
        ]
    if intersection:
        comparisons = [
            (arm, 'fixed_intersection', domain)
            for arm in (*INTERSECTION_ARMS, *GUARDED_INTERSECTIONS)
            if arm != 'fixed_intersection' and arm in rows[0]['counts']
            for domain in ('overlap', 'conflict', 'all')
        ]
    if complete:
        comparisons = [
            (COMPLETED_DECAY, 'V3', 'all'),
            (COMPLETED_DECAY, 'point_v4', 'all'),
            (COMPLETED_DECAY, 'current_completed', 'all'),
            (COMPLETED_DECAY, 'current_completed', 'outside_A'),
            ('current_completed', 'compatible_fused', 'all'),
            ('current_completed', 'point_v4', 'grey'),
            ('current_completed', 'compatible_fused', 'grey'),
        ]
    table = []
    for arm, ref, area in comparisons:
        record = dict(arm=arm, reference=ref, domain=area, splits={})
        for n in VOCABS:
            a, b = [np.asarray([r['counts'][name][n][area] for r in rows]) for name in (arm, ref)]
            diff = scores(a[samples].sum(1))-scores(b[samples].sum(1))
            mean = scores(a.sum(0))[0]-scores(b.sum(0))[0]
            wins = (scores(a)>scores(b)).sum(0)
            record['splits'][n] = {m: dict(delta=float(mean[i]), wins=int(wins[i]),
                                         ci95=np.percentile(diff[:,i], (2.5, 97.5)).tolist())
                                   for i,m in enumerate(('mIoU', 'mAcc'))}
        table.append(record)
    return table


def add_guarded_intersections(report, groups):
    """Join evaluations from disjoint overlap groups using exact confusion counts."""
    for entry in report['by_scene'].values():
        counts = entry['counts']
        for name, (compatible, conflict) in GUARDED_INTERSECTIONS.items():
            counts[name] = {}
            for n in VOCABS:
                fixed = counts['fixed_intersection'][n]
                joined = dict(fixed)
                joined['compatible_overlap'] = counts[compatible][n]['compatible_overlap']
                joined['conflict'] = counts[conflict][n]['conflict']
                overlap = np.asarray(joined['compatible_overlap']) + joined['conflict']
                np.testing.assert_array_equal(overlap[0], fixed['overlap'][0])
                joined['overlap'] = overlap.tolist()
                joined['all'] = (np.asarray(fixed['all']) - fixed['overlap'] + overlap).tolist()
                counts[name][n] = joined
    report['arms'] = list(dict.fromkeys([*report['arms'], *GUARDED_INTERSECTIONS]))
    report['guarded_intersections'] = GUARDED_INTERSECTIONS
    report['metrics'] = report_metrics(report, groups)


def finalize_report(report, groups, *, a_only=False, intersection=False, complete=False):
    cohorts = report['cohorts']
    if intersection:
        add_guarded_intersections(report, groups)
    report['cohort_metrics'] = {
        cohort: report_metrics({'by_scene': {s: report['by_scene'][s] for s in scenes}}, groups)
        for cohort, scenes in cohorts.items()
    }
    phase = dict(a_only=a_only, intersection=intersection, complete=complete)
    report['paired'] = {'all': stage_pairs(list(report['by_scene'].values()), **phase)}
    if len(cohorts) > 1:
        report['paired']['fresh'] = stage_pairs([report['by_scene'][s] for s in cohorts['fresh']], **phase)


def run_a_semantics(scene, work, joint, maps, chunk, reference):
    ctx, core, banks = load_context(scene, work, joint)
    source = point_sources(ctx, joint)
    features, _, _, _, votes, _, activity, point = prototype_inputs(
        ctx, banks, source, None, chunk, joint, set(A_POOLS), core, score_memberships=True)
    truth, _ = train_ground_truth(scene, V3/'geometry', maps)
    ids, membership = ctx['ids'], ctx['aa']
    truth = {n: labels[ids] for n, labels in truth.items()}
    exclusive = np.bincount(ids)[ids] == 1
    axes = dict(A_memberships=np.ones(len(ids), bool), single_A_memberships=exclusive,
                U_memberships=core, A_other_memberships=~core)
    prediction = {'point_v4': point['point_v4']}
    for name, feature in features.items():
        prediction[name] = {n: pred[membership] for n, pred in readout(joint, feature).items()}
    counts = {name: score_labels(pred, truth, axes) for name, pred in prediction.items()}
    comparison = {}
    for new, old in (('point_v4', 'point_v4'), ('direct_odise50', 'direct_odise50/fixed')):
        comparison[new] = {}
        for n in VOCABS:
            revised = np.asarray(counts[new][n]['A_memberships'])
            expected = np.asarray(reference[old][n]['A_memberships'])
            np.testing.assert_array_equal(revised[0], expected[0])
            comparison[new][n] = int(np.abs(revised - expected).sum())
    return counts, dict(A_memberships=len(ids), single_A_memberships=int(exclusive.sum()),
                        regions=ctx['a_count'], votes=votes, changed_weight=activity,
                        previous_counts_l1=comparison)


def run_intersection(scene, work, joint, maps, chunk, reference, *, complete=False):
    ctx, core, banks = load_context(scene, work, joint)
    _, baseline, archive, _, _ = point_variants(ctx, joint, chunk, keep_base=False, fill_grey=False)
    with np.load(V3/'geometry/train'/f'{scene}.npz', allow_pickle=False) as geometry:
        normals = geometry['normal']
        edges = geometry['edges'] if complete and 'edges' in geometry.files else None
    originally_filled, _, _ = apply_gray_completion(ctx, normals, baseline, archive)
    original_pred = readout(joint, baseline)
    source = point_sources(ctx, joint)
    features, native, pooled_pixel, pooled_odise, _, _, activity, _ = prototype_inputs(
        ctx, banks, source, None, chunk, joint, {INTERSECTION_POOL}, core)
    proto = features[INTERSECTION_POOL]
    del banks
    if not complete:
        del archive

    def choose(rows, agreement):
        return choose_consensus(ctx['ids'], ctx['verts'], rows, ctx['camera_seen'],
                                ctx['kind'], agreement, None)

    original = choose(ctx['native'], ctx['agreement'])
    multiplicity = np.bincount(ctx['ids'], minlength=len(baseline))
    single, overlap = multiplicity == 1, multiplicity > 1
    conflict = np.zeros_like(overlap)
    conflict[ctx['verts']] = original['conflict']
    assert not (conflict & ~overlap).any()
    unopposed = overlap & ~conflict
    fused = choose(normalize(proto, dim=1)[ctx['aa']], ctx['agreement'])
    exclusive_rows = np.flatnonzero(single[ctx['ids']])
    positions = np.searchsorted(ctx['verts'], ctx['ids'][exclusive_rows])
    exclusive_rows = exclusive_rows[~original['unresolved'][positions]]
    exclusive_ids = ctx['ids'][exclusive_rows]
    pool_pred = readout(joint, proto)
    frozen = {n: y.copy() for n, y in original_pred.items()}
    for n in VOCABS:
        frozen[n][exclusive_ids] = pool_pred[n][ctx['aa'][exclusive_rows]]

    truth, _ = train_ground_truth(scene, V3/'geometry', maps)
    axes = dict(all=np.ones_like(overlap), single_A=single, overlap=overlap,
                conflict=conflict, compatible_overlap=unopposed)
    if complete:
        axes.update(grey=~ctx['visible'], outside_A=ctx['visible'] & ~(single | overlap))
    counts = {'point_v4': score_labels(original_pred, truth, axes),
              'fixed_intersection': score_labels(frozen, truth, axes)}
    changed = {}
    resolved = {}
    methods = [('compatible_fused', fused, False, None)]
    completion_stats = {}
    if not complete:
        regional_rows = native[ctx['aa']]
        compatible = choose(regional_rows, ctx['agreement'])
        boost = overlap_agreement(ctx, pooled_pixel, pooled_odise, source[0], source[1], overlap, chunk)
        matched_local = choose(regional_rows, boost)
        del regional_rows
        all_equal = {'keep': np.ones(len(ctx['ids']), bool),
                     'unresolved': np.zeros(len(ctx['verts']), bool)}
        camera_weight = (1+ctx['camera_seen'].sum(1)).astype(np.float32)
        methods.extend((
            ('all_equal', all_equal, False, None),
            ('one_winner', compatible, True, None),
            ('compatible_equal', compatible, False, None),
            ('compatible_cameras', compatible, False, camera_weight),
            ('compatible_local', matched_local, False, None),
            ('half_pointwise', compatible, False, None),
        ))
    for name, choice, winner, weights in methods:
        ids, vectors = overlap_vectors(ctx, proto, choice, source[2], overlap, winner,
                                       chunk, row_weights=weights)
        chosen = ~choice['unresolved'][np.searchsorted(ctx['verts'], ids)]
        if name == 'half_pointwise':
            vectors[chosen] = .5*normalize(baseline[ids[chosen]], dim=1) + .5*normalize(vectors[chosen], dim=1)
            vectors[~chosen] = baseline[ids[~chosen]]
        pred = {n: y.copy() for n, y in frozen.items()}
        for n, y in readout(joint, vectors).items():
            pred[n][ids] = y
            np.testing.assert_array_equal(pred[n][~overlap], frozen[n][~overlap])
        counts[name] = score_labels(pred, truth, axes)
        changed[name] = {n: int(np.count_nonzero(pred[n][ids] != frozen[n][ids])) for n in VOCABS}
        resolved[name] = int(chosen.sum())
        if complete:
            baseline[exclusive_ids] = proto[ctx['aa'][exclusive_rows]]
            baseline[ids] = vectors
            new_filled, owner, reliable = apply_gray_completion(ctx, normals, baseline, archive)
            assert torch.isfinite(baseline).all()
            finished = readout(joint, baseline)
            completion_stats.update(original_same_surface=len(originally_filled), new_same_surface=len(new_filled),
                                    changed_gray_labels={n: int(np.count_nonzero(
                                        finished[n][axes['grey']] != pred[n][axes['grey']])) for n in VOCABS},
                                    readout_roundoff_on_visible={n: int(np.count_nonzero(
                                        finished[n][ctx['visible']] != pred[n][ctx['visible']])) for n in VOCABS})
            for n in VOCABS:
                np.testing.assert_array_equal(finished[n][axes['outside_A']], original_pred[n][axes['outside_A']])
                finished[n][ctx['visible']] = pred[n][ctx['visible']]
            counts['current_completed'] = score_labels(finished, truth, axes)
            if edges is None:
                graph = ctx['graph'].tocoo()
                keep = graph.row < graph.col
                edges = np.column_stack((graph.row[keep], graph.col[keep]))
            unit_normals = normalize(torch.as_tensor(normals), dim=1).numpy()
            surface = local_surface_graph(ctx['xyz'], unit_normals, edges, owner)
            decayed = apply_A_decay(baseline, proto, ctx['xyz'], surface, ctx['visible'],
                                    ctx['all_a'], owner, reliable)
            assert axes['outside_A'][decayed].all()
            # Score the same final field. Reuse the unchanged readout for all other points.
            for n, labels in readout(joint, baseline, ids=decayed).items():
                finished[n][decayed] = labels
            counts[COMPLETED_DECAY] = score_labels(finished, truth, axes)
            weights, sizes = np.unique(overlap_confidence(multiplicity, ctx['verts'], fused),
                                      return_counts=True)
            completion_stats.update(affected_outside_A=len(decayed),
                                    confidence_counts={f'{w:.2f}': int(s) for w,s in zip(weights,sizes,strict=True)})
            v3 = json.loads((V3/'teacher-metrics/train'/f'{scene}.json').read_bytes())['counts']
            counts['V3'] = {n: {'all': v3[n]} for n in VOCABS}
            for n in VOCABS:
                np.testing.assert_array_equal(v3[n][0], counts['point_v4'][n]['all'][0])

    parity = {}
    for n in VOCABS:
        revised = np.asarray(counts['point_v4'][n]['all'])
        expected = np.asarray(reference['point_v4'][n]['all'])
        np.testing.assert_array_equal(revised[0], expected[0])
        parity[n] = int(np.abs(revised - expected).sum())
    return counts, dict(regions=ctx['a_count'], changed_weight=activity, **completion_stats,
                        domains={k: int(v.sum()) for k, v in axes.items()},
                        changed_predictions=changed, resolved=resolved, v4_reference_counts_l1=parity)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--fresh-count', type=int, default=12)
    p.add_argument('--add-guarded-overlap', action='store_true',
                   help='Score compatible-only policies from an already completed intersection report')
    protocols = p.add_mutually_exclusive_group()
    protocols.add_argument('--a-semantic-reference', type=Path,
                           help='Compare 5:5 and U-based fusion before overlap on the same completed cohort')
    protocols.add_argument('--intersection-reference', type=Path,
                           help='Compare overlapping A reducers on the same completed cohort')
    protocols.add_argument('--final-reference', type=Path,
                           help='Run the selected overlap rule with gray completion on a subset of the prior cohort')
    args = p.parse_args()
    if args.fresh_count < 1:
        p.error('--fresh-count must be positive')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    reference_path = args.a_semantic_reference or args.intersection_reference or args.final_reference
    reference = json.loads(reference_path.read_bytes()) if reference_path else None
    cohorts = reference['cohorts'] if reference else choose_scenes(args.cache, args.fresh_count)
    if reference:
        scene_set = {s for scenes in cohorts.values() for s in scenes}
        if scene_set != reference['by_scene'].keys() or not scene_set <= set(split_lists()['train']):
            p.error('The reference must be a complete official train report')
    if args.final_reference:
        fresh = cohorts['fresh']
        if args.fresh_count > len(fresh):
            p.error('--fresh-count exceeds the number of fresh rooms in the reference report')
        cohorts = {'fresh': sorted(fresh, key=lambda s: sha256(f'{COMPLETION_SEED}/{s}'.encode()).digest())
                   [:args.fresh_count]}
    if args.out.exists():
        report = json.loads(args.out.read_bytes())
        assert report['cohorts'] == cohorts
        if reference_path:
            assert report.get('reference', report.get('a_semantic_reference')) == str(reference_path)
        if args.final_reference and COMPLETED_DECAY not in report.get('arms', []):
            p.error('Use a new --out path for the recipe with outside-A decay')
    else:
        report = dict(cohorts=cohorts, seed=SEED, by_scene={}, arms=ARMS, split='official ScanNet train',
                      fusion=dict(odise_share=DIRECT_SHARES, lseg_share='1-odise_share',
                                  space='existing common 768-D projection',
                                  pooling='arithmetic mean of direct sums without per-point normalization',
                                  odise_input='V4 point observation with 35% associated A and 65% direct ODISE when both exist'),
                      stage_A='every (A, vertex) membership before overlap; a shared vertex appears once per containing A',
                      stage_A_point_v4='V4 calibrated per-membership visual semantics before resolving overlapping A',
                      stage_B='fixed only changes single A, overlap_only only changes intersections, pooled_consensus changes both',
                      gray='controlled arms preserve original gray predictions; replay uses existing donors and completion rule with updated features')
        if args.a_semantic_reference:
            report['arms'] = A_POOLS
            report['reference'] = str(reference_path)
            del report['fusion'], report['stage_B'], report['gray']
            report['fusion'] = {
                'direct_odise50': '0.50 LSeg + 0.50 ODISE; arithmetic mean of unnormalized sums',
                'unit_mean': 'V4 calibrated sum; per-point unit normalization then arithmetic mean',
                'core_soft': 'same calibrated pooling; ODISE gain 2x or 0.5x for cosine gap beyond 0.03',
                'soft_m0.03_up2_down1': 'same calibrated pooling; boost ODISE by 2x only if its cosine leads by more than 0.03',
            }
        elif args.intersection_reference:
            report['arms'] = INTERSECTION_ARMS
            report['reference'] = str(reference_path)
            report['fusion'] = INTERSECTION_POOL
            report['stage_B'] = 'only the intersection reduction changes; single-A output frozen to tuned pooled semantics'
            report['gray'] = 'original V4 gray and outside-A results identical across all arms'
        elif args.final_reference:
            report['arms'] = ('point_v4', 'compatible_fused', 'current_completed', COMPLETED_DECAY, 'V3')
            report['reference'] = str(reference_path)
            report['seed'] = COMPLETION_SEED
            report['fusion'] = INTERSECTION_POOL
            report['stage_B'] = '768-D compatible A prototypes equally averaged; unresolved vertices fall back to direct semantics'
            report['gray'] = 'same V4 confidence and ownership eligibility; refill gray with updated post-overlap donor vectors'
            report['outside_A_decay'] = dict(radius_metres=RADIUS, max_weight=WEIGHT_CAP,
                                             scope='strictly visible outside all A, after gray completion')
        save_json(args.out, report)
    if report.get('paired') and not args.add_guarded_overlap:
        return
    groups = {n: {'all': np.ones(int(n), bool)} for n in VOCABS}
    with np.load(V3/'inputs/eval-text-banks.npz', allow_pickle=False) as bank:
        groups['200'].update({g: bank[g] for g in ('head', 'common', 'tail')})
    if args.add_guarded_overlap:
        if not args.intersection_reference or not report.get('paired'):
            p.error('--add-guarded-overlap requires a completed --intersection-reference report')
        finalize_report(report, groups, intersection=True)
        save_json(args.out, report)
        return
    joint = JointCalibration.from_file(V3/'inputs/joint-projection.npz')
    maps, thermal = label_maps(), ThermalGuard()
    models = None
    total = sum(map(len, cohorts.values()))
    for group, scenes in cohorts.items():
        for scene in scenes:
            if scene in report['by_scene']:
                continue
            start = monotonic()
            with tempfile.TemporaryDirectory(prefix=f'v4-A-direct-{scene}-', dir=V4/'staging') as temp:
                work = args.cache
                if group == 'fresh':
                    work = Path(temp)
                    if models is None:
                        models = (load_frozen_model(), visual_encoder(Path('weights').resolve()))
                    (net, transform), encoder = models
                    capture(scene, work, net.cuda(), transform, encoder.cuda(), thermal,
                            reference_geometry=V3/'geometry/train'/f'{scene}.npz',
                            frame_batch=4, prefetch_io=True)
                    net.cpu()
                    encoder.cpu()
                    torch.cuda.empty_cache()
                for chunk in (CHUNK, 2048, 1024, 512):
                    try:
                        if args.a_semantic_reference:
                            counts, stats = run_a_semantics(scene, work, joint, maps, chunk,
                                                            reference['by_scene'][scene]['counts'])
                        elif args.intersection_reference:
                            counts, stats = run_intersection(scene, work, joint, maps, chunk,
                                                             reference['by_scene'][scene]['counts'])
                        elif args.final_reference:
                            counts, stats = run_intersection(scene, work, joint, maps, chunk,
                                                             reference['by_scene'][scene]['counts'], complete=True)
                        else:
                            counts, stats = run(scene, work, joint, maps, ARMS, chunk,
                                                deployment_arm=DEPLOY, score_memberships=True)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if chunk == 512:
                            raise
                        print(scene, 'retrying with smaller semantic blocks', flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
            report['by_scene'][scene] = dict(counts=counts, stats=stats, seconds=monotonic()-start)
            report['metrics'] = report_metrics(report, groups)
            save_json(args.out, report)
            if args.intersection_reference:
                domain = 'overlap'
                preview = ('fixed_intersection', 'one_winner', 'compatible_equal',
                           'compatible_cameras', 'half_pointwise')
            elif args.final_reference:
                domain = 'all'
                preview = ('V3', 'point_v4', 'current_completed', COMPLETED_DECAY)
            elif args.a_semantic_reference:
                domain = 'A_memberships'
                preview = ('point_v4', *A_POOLS)
            else:
                domain = 'all'
                preview = ('point_v4', *DEPLOY)
            print(len(report['by_scene']), '/', total, group, scene, round(monotonic()-start, 1), {
                a: [round(report['metrics'][a][n][domain]['all']['mIoU'], 3) for n in VOCABS]
                for a in preview}, flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    finalize_report(report, groups, a_only=bool(args.a_semantic_reference),
                    intersection=bool(args.intersection_reference), complete=bool(args.final_reference))
    save_json(args.out, report)


if __name__ == '__main__':
    main()
