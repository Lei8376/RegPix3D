"""Check candidate membership decisions by layout, objects and ScanNet200 tail cohorts."""

import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import labels_for_scene
from layout_membership import GROUPS, LAYOUT


RISK_FIELDS = dict(B='layout_risk_LSeg', C='layout_risk_ODISE', D='layout_risk_fusion',
                   ShuffleLSeg='layout_risk_shuffle_pixel', ShuffleODISE='layout_risk_shuffle_region')


def tail_labels(path):
    tree = ast.parse(path.read_text())
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'TAIL_CATS_SCANNET_200'
            for target in statement.targets
        ):
            return set(ast.literal_eval(statement.value))
    raise RuntimeError(f'Cannot locate ScanNet200 tail classes in {path}')


def average_precision(score, target):
    if not target.any():
        return None
    order = np.argsort(-score,kind='stable')
    y = target[order]
    boundaries = np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
    accum = y.cumsum()[boundaries]
    threshold_positive = np.diff(np.r_[0,accum])
    return float(((threshold_positive/accum[-1]) * accum/(boundaries+1)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('fused','results','mesh','label-constants'):
        parser.add_argument(f'--{arg}',type=Path,required=True)
    args = parser.parse_args()
    tail = tail_labels(args.label_constants)
    manifest = json.loads((args.fused/'manifest.json').read_text())
    with (args.results/'candidates.csv').open() as handle:
        rows = [row for row in csv.DictReader(handle) if row['track']=='instance' and row['matched']=='True']
    base = {(r['scene'],r['candidate']):r for r in rows if r['group']=='A'}
    edible = ('all','layout','other objects','ScanNet200 tail')
    accum = {name:{g:[] for g in GROUPS} for name in edible}
    edited = {name:{g:np.zeros(4,np.int64) for g in GROUPS} for name in edible}
    samples = []
    protected = np.zeros((2,2),np.int64)
    for row in rows:
        cohort = 'layout' if row['gt_name'] in LAYOUT else 'other objects'
        strata = ['all',cohort]+(['ScanNet200 tail'] if row['gt_name'] in tail else [])
        for name in strata:
            accum[name][row['group']].append(row)
    for scene, item in manifest['scenes'].items():
        with np.load(args.fused/f'{scene}_geometry.npz') as geometry:
            xyz = geometry['xyz']
        labels = labels_for_scene(args.mesh,scene,xyz)[0]['instance']
        for candidate in item['candidates']:
            key = candidate['candidate']
            row = base.get((scene,key))
            if row is None:
                continue
            cohort = 'layout' if row['gt_name'] in LAYOUT else 'other objects'
            strata = ['all',cohort]+(['ScanNet200 tail'] if row['gt_name'] in tail else [])
            with np.load(args.fused/scene/f'{key}.npz') as d:
                local = labels[d['roi']]
                annotated = (local >= 0) & d['known']
                in_target = local == int(row['gt_id'])
                wide = d['hard_A']
                edit = d['layout_editable'] & annotated
                if edit.any():
                    samples.append(np.column_stack([~in_target[edit],
                                                    *[d[field][edit] for field in RISK_FIELDS.values()]]))
                high = edit & (d['layout_risk_LSeg'] >= .58)
                endorsed = d['odise_protection']
                for slot, support in enumerate((~endorsed,endorsed)):
                    protected[slot] += [(high & support & in_target).sum(),
                                        (high & support & ~in_target).sum()]
                for group in GROUPS:
                    hard = d[f'hard_{group}']
                    removed = wide & ~hard & annotated
                    added = hard & ~wide & annotated
                    delta = [(removed & ~in_target).sum(),(removed & in_target).sum(),
                             (added & in_target).sum(),(added & ~in_target).sum()]
                    for name in strata:
                        edited[name][group] += delta
    coverage = {}
    fields = ('boundary_f1','leakage','miss','mask_iou')
    for name in edible:
        block = {}
        for group, items in accum[name].items():
            vals = {metric:[float(r[metric]) for r in items if r[metric]] for metric in fields}
            block[group] = dict(candidates=len(items), classes=len({r['gt_name'] for r in items}),
                                scores={metric:float(np.mean(values)) if values else None
                                        for metric,values in vals.items()},
                                edits=dict(zip(('correct_remove','wrong_remove','correct_add','wrong_add'),
                                               map(int,edited[name][group]))))
        coverage[name] = block
    risk = {}
    if samples:
        sampled = np.concatenate(samples)
        outcome = sampled[:,0].astype(bool)
        risk['vertex_observations'] = len(sampled)
        risk['unneeded_fraction'] = float(outcome.mean())
        for index, group in enumerate(RISK_FIELDS,1):
            scores = sampled[:,index]
            ranking = {'AP': average_precision(scores,outcome)}
            high_score = (scores > 0) & (scores >= np.quantile(scores,.95))
            ranking['high_count'] = int(high_score.sum())
            ranking['high_precision'] = float(outcome[high_score].mean()) if high_score.any() else None
            risk[group] = ranking
    (args.results/'layout-audit.json').write_text(json.dumps(dict(cohorts=coverage,
                risk=risk, high_lseg_points_by_odise_protection=protected.tolist()),indent=2))


if __name__ == '__main__':
    main()
