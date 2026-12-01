"""Decode finalized Sonata teacher targets and score them separately from training."""

from project_paths import LABEL_TABLE

import argparse
import csv
import json
from pathlib import Path
import runpy
import time

import numpy as np
import torch
from torch.nn import functional as F

from sonata_full_data import DATASET, OUTPUT, ROOT, save_json, save_npz, split_lists

ARMS = ('dual', 'lseg', 'odise')
VOCABULARIES = ('20', '200')
CONSTANTS = Path('scene-miou-results/scannet200_constants.py')
TSV = LABEL_TABLE
NYU20 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39)


def load_banks(path, device):
    with np.load(path, allow_pickle=False) as data:
        return {num: tuple(torch.as_tensor(data[f'{feature}{num}'], device=device, dtype=torch.float32)
                           for feature in ('pixel', 'clip', 'native')) for num in VOCABULARIES}


def standardize(x):
    return (x - x.mean(1, keepdim=True)) / x.std(1, correction=0, keepdim=True).clamp_min(.01)


@torch.inference_mode()
def save_predictions(path, pixel_strict, pixel_relative, strict, relative, owners,
                     region_clip, region_native, banks):
    """Read the full-size counterparts of the sampled pixel and stored region targets."""
    device = pixel_strict.device
    vertices = len(owners)
    known = strict | relative
    use = np.flatnonzero(known)
    clip = F.normalize(torch.as_tensor(region_clip, device=device).float(), dim=1)
    native = F.normalize(torch.as_tensor(region_native, device=device).float(), dim=1)
    result = {f'{num}_{arm}': np.full(vertices, -1, np.int16) for num in banks for arm in ARMS}
    weights = {k: float(np.clip((int(k) / 40.) ** 1.55, .30, 4.)) for k in banks}
    region = {num: .65 * standardize(clip @ c.T) + .35 * standardize(native @ n.T)
              for num, (_, c, n) in banks.items()}
    for indices in np.array_split(use, max(1, (len(use) + 8191) // 8192)):
        take = torch.as_tensor(indices, device=device)
        choose_relative = torch.as_tensor(relative[indices], device=device)
        point = F.normalize(torch.where(choose_relative[:, None], pixel_relative[take].float(),
                                        pixel_strict[take].float()), dim=1)
        q = torch.as_tensor(owners[indices], device=device)
        have_region = q >= 0
        for num, (pixel_text, _, _) in banks.items():
            ls = standardize(point @ pixel_text.T)
            od = region[num][q.clamp_min(0)] if len(clip) else torch.zeros_like(ls)
            result[f'{num}_lseg'][indices] = ls.argmax(1).short().cpu().numpy()
            result[f'{num}_odise'][indices] = od.argmax(1).masked_fill(~have_region, -1).short().cpu().numpy()
            result[f'{num}_dual'][indices] = (ls + weights[num] * od * have_region[:, None]).argmax(1).short().cpu().numpy()
    save_npz(path, compressed=True, **result)


def label_maps():
    ids = runpy.run_path(str(CONSTANTS))['VALID_CLASS_IDS_200']
    n40 = {v: i for i, v in enumerate(NYU20)}
    fine_index = {v: i for i, v in enumerate(ids)}
    coarse, fine = {}, {}
    with TSV.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            name = row['raw_category']
            coarse.setdefault(name, n40.get(int(row['nyu40id']), -1))
            fine.setdefault(name, fine_index.get(int(row['id']), -1))
    return coarse, fine


def train_ground_truth(scene, root, maps):
    from build_sonata_v1_data import val_labels

    target = root / 'train' / f'{scene}.npz'
    with np.load(target, allow_pickle=False) as f:
        coord = f['coord']
    source = DATASET / 'scannet_3d' / 'train' / f'{scene}_vh_clean_2.pth'
    packed_xyz, _, packed_labels = torch.load(source, map_location='cpu', weights_only=False)
    directory = root / 'assets' / 'train-eval' / scene
    fine = val_labels(scene, directory, maps[1])
    if len(fine) != len(coord):
        raise ValueError(f'{scene}: official ScanNet200 annotations differ in vertex count from the target')
    if np.array_equal(coord, packed_xyz):
        coarse = np.where((packed_labels >= 0) & (packed_labels < 20), packed_labels, -1).astype(np.int16)
        provenance = 'packed-ScanNet20'
    else:
        # Alternate targets are generated from the corresponding official v2 mesh.
        coarse = val_labels(scene, directory, maps[0])
        provenance = 'v2-aggregation-on-alternate-mesh'
    return {'20': coarse, '200': fine}, provenance


def val_ground_truth(scene, root):
    with np.load(root / 'val' / f'{scene}.npz', allow_pickle=False) as f:
        return {n: f[f'truth{n}'] for n in VOCABULARIES}, 'official-val'


def confusion(pred, truth, n):
    if pred.shape != truth.shape:
        raise ValueError(f'Prediction and ground truth vertex count differ: {len(pred)} != {len(truth)}')
    valid = truth >= 0
    y, g = truth[valid], pred[valid]
    have = g >= 0
    correct = y[y == g]
    return (np.bincount(y, minlength=n), np.bincount(g[have], minlength=n),
            np.bincount(correct, minlength=n), np.bincount(y[have], minlength=n))


def metrics(rows, filter_by):
    gt, predicted, tp, covered = rows
    supported = filter_by & (gt > 0)
    total = int(gt[filter_by].sum())
    return dict(mIoU=float(100 * (tp[supported] / (gt + predicted - tp)[supported]).mean()) if total else None,
                mAcc=float(100 * (tp[supported] / gt[supported]).mean()) if total else None,
                gt_classes=int(supported.sum()), gt_points=total,
                coverage=float(100 * covered[filter_by].sum() / total) if total else None)


def score_scene(scene, split, root, maps):
    truth, source = train_ground_truth(scene, root, maps) if split == 'train' else val_ground_truth(scene, root)
    prediction = root / 'teacher-predictions' / split / f'{scene}.npz'
    with np.load(prediction, allow_pickle=False) as f:
        counts = {n: {arm: np.stack(confusion(f[f'{n}_{arm}'], truth[n], int(n))).tolist()
                      for arm in ARMS} for n in VOCABULARIES}
    return dict(scene=scene, gt_source=source, counts=counts)


def assets_ready(scene, split, root):
    if not (root / 'teacher-predictions' / split / f'{scene}.npz').is_file():
        return False
    if split == 'val':
        return (root / 'val' / f'{scene}.npz').is_file()
    directory = root / 'assets' / 'train-eval' / scene
    return all((directory / f'{scene}{ending}').is_file() for ending in
               ('.aggregation.json', '_vh_clean_2.0.010000.segs.json'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=('train', 'val'))
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--out', type=Path, default=OUTPUT / 'teacher-metrics')
    p.add_argument('--banks', type=Path, default=OUTPUT / 'eval-text-banks.npz')
    p.add_argument('--scenes', nargs='+')
    p.add_argument('--wait', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    official = split_lists()[a.split]
    names = a.scenes or official
    if not set(names) <= set(official):
        p.error('requested scene is outside the official split')
    maps = label_maps()
    directory = a.out / a.split
    directory.mkdir(parents=True, exist_ok=True)
    pending = {s for s in names if not (directory / f'{s}.json').exists()}
    error_report = a.out / f'{a.split}-errors.json'
    previous_errors = json.loads(error_report.read_text()) if error_report.is_file() else {}
    errors = {scene: message for scene, message in previous_errors.items() if scene in pending}
    retry_after = {}
    while pending:
        ready = [s for s in names if s in pending and time.monotonic() >= retry_after.get(s, 0.)
                 and assets_ready(s, a.split, a.root)]
        if not ready:
            if not a.wait:
                raise RuntimeError(f'{len(pending)} teacher scores still require predictions or GT')
            time.sleep(30)
            continue
        for scene in ready:
            try:
                result = score_scene(scene, a.split, a.root, maps)
            except (ValueError, OSError, RuntimeError) as exc:
                if not a.wait:
                    raise
                errors[scene] = str(exc)
                retry_after[scene] = time.monotonic() + 300
                save_json(error_report, errors)
                print(f'{a.split} {scene}: {exc}', flush=True)
                continue
            if scene in errors:
                errors.pop(scene)
                save_json(error_report, errors)
            save_json(directory / f'{scene}.json', result)
            pending.remove(scene)
            print(f'{a.split} {scene}: {len(names)-len(pending)}/{len(names)}', flush=True)
    rows = [json.loads((directory / f'{scene}.json').read_text()) for scene in names]
    with np.load(a.banks, allow_pickle=False) as f:
        frequency = {n: f[n].astype(bool) for n in ('head', 'common', 'tail')}
    pooled = {}
    for n in VOCABULARIES:
        subset = {'all': np.ones(int(n), bool)}
        if n == '200':
            subset.update(frequency)
        pooled[n] = {arm: {name: metrics(counts, select) for name, select in subset.items()}
                     for arm in ARMS for counts in [np.sum([r['counts'][n][arm] for r in rows], axis=0)]}
    suffix = '' if set(names) == set(official) else '-sample'
    save_json(a.out / f'{a.split}{suffix}-summary.json', dict(
        split=a.split, official_scenes=len(official), evaluated_scenes=len(rows),
        missing_scene_count=len(official)-len(rows), representation='dense LSeg + V1 mask group ODISE',
        aggregation='pooled point confusion on all annotated points, no prediction counts as missed',
        gt_sources={source: sum(row['gt_source'] == source for row in rows)
                    for source in sorted({r['gt_source'] for r in rows})}, metrics=pooled))
    print(json.dumps(pooled), flush=True)


if __name__ == '__main__':
    main()
