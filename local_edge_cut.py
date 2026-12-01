"""Edit full-view ScanNet masks with GPU pixel affinities and a local binary mesh cut."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow
from scipy.special import expit
import torch

from fuse import View, connected_prediction, normalized

GROUPS = ('A', 'B', 'C', 'D', 'ShuffleODISE', 'ShuffleLSeg', 'GrowEqual')
PAIRS = (('A','GrowEqual'), ('B','A'), ('C','A'), ('D','A'), ('D','B'), ('D','C'),
         ('D','ShuffleODISE'), ('D','ShuffleLSeg'), ('D','GrowEqual'))
PARAMETERS = dict(band_m=.12, min_views=2, high_quantile=.82, low_quantile=.45,
                  geometry_penalty=.12, baseline_preference=.08, vote_strength=.55,
                  odise_strength=.40, edge_distance_bins_m=(.012, .022, .036, .06))


def edge_cosine(features, endpoints, batch_size):
    try:
        on_device = torch.as_tensor(features, device='cuda')
    except torch.OutOfMemoryError:
        on_device = None
    if on_device is None:
        torch.cuda.empty_cache()
    scores = np.empty(len(endpoints), np.float32)
    start, retries = 0, int(on_device is None)
    while start < len(endpoints):
        stop = min(start + batch_size, len(endpoints))
        try:
            ids = endpoints[start:stop]
            if on_device is None:
                left = torch.as_tensor(features[ids[:, 0]], device='cuda')
                right = torch.as_tensor(features[ids[:, 1]], device='cuda')
            else:
                positions = torch.as_tensor(ids, device='cuda')
                left, right = on_device[positions[:, 0]], on_device[positions[:, 1]]
            scores[start:stop] = (1 - (left * right).sum(dim=1)).cpu().numpy()
        except torch.OutOfMemoryError:
            if batch_size <= 32:
                raise
            batch_size //= 2
            retries += 1
        else:
            start = stop
        finally:
            left = right = None
        if start != stop:
            torch.cuda.empty_cache()
    return scores, retries


def owners(view):
    label = np.full(len(view.ids), -1, np.int32)
    if len(view.masks):
        present = view.masks.any(axis=0)
        label[present] = view.masks[:, present].argmax(axis=0)
    return label


def pixel_affinity(edges, lengths, views, labels, rng, batch_size):
    distance_bin = np.digitize(lengths, PARAMETERS['edge_distance_bins_m'])
    visible = np.zeros(len(edges), np.int16)
    mask_breaks, high, low = (np.zeros_like(visible) for _ in range(3))
    retries, gpu_seconds = 0, 0.
    for name, view in views.items():
        lookup = view.lookup[edges]
        ids = np.flatnonzero((lookup >= 0).all(axis=1))
        if not len(ids):
            continue
        labels_view = labels[name][lookup[ids]]
        # Require labeled endpoints for common support and placebo stratification.
        ids = ids[(labels_view >= 0).all(axis=1)]
        if not len(ids):
            continue
        ends = lookup[ids]
        start = time.monotonic()
        dense, downgraded = edge_cosine(view.features, ends, batch_size)
        gpu_seconds += time.monotonic() - start
        retries += downgraded
        visible[ids] += 1
        mask_breaks[ids] += labels[name][ends[:, 0]] != labels[name][ends[:, 1]]
        for level in np.unique(distance_bin[ids]):
            part = np.flatnonzero(distance_bin[ids] == level)
            sample = dense[part] if len(part) >= 64 else dense
            lo, hi = np.quantile(sample, [PARAMETERS['low_quantile'], PARAMETERS['high_quantile']])
            low[ids[part]] += dense[part] <= lo
            high[ids[part]] += dense[part] >= hi
    n = np.maximum(visible, 1)
    reliable = visible >= PARAMETERS['min_views']
    barrier = np.where(reliable & (high >= 2), np.clip(2*high/n-1, 0, 1), 0)
    join = np.where(reliable & (low >= 2), np.clip(2*low/n-1, 0, 1), 0)
    affinity = ((1 + .75*join) * (1 - .72*barrier)).astype(np.float32)
    fake = affinity.copy()
    # Shuffle only among edges with comparable length, view support, and ODISE shape agreement.
    strata = np.column_stack([distance_bin, visible, np.minimum((3*mask_breaks/n).astype(int), 2)])
    for row in np.unique(strata[reliable], axis=0):
        member = np.flatnonzero((strata == row).all(axis=1))
        fake[member] = rng.permutation(affinity[member])
    stats = dict(edges=len(edges), supported=int(reliable.sum()), barriers=int((barrier > 0).sum()),
                 barriers_odise_never_cut=int(((barrier > 0) & (mask_breaks == 0)).sum()),
                 joins=int((join > 0).sum()), cuda_edge_seconds=gpu_seconds, memory_retries=retries)
    return affinity, fake, barrier, stats


def candidate_evidence(row, roi, stable_background, views, labels, permutations):
    terms = []
    for match in row['associations']:
        name, query = match['frame'], match['query_id']
        lookup = views[name].lookup[roi]
        ids = np.flatnonzero(lookup >= 0)
        owner = labels[name][lookup[ids]]
        valid = owner >= 0
        terms.append((name, query, ids[valid], owner[valid]))
    positives = np.zeros(len(roi), np.int16)
    negatives = np.zeros_like(positives)
    for _, query, ids, owner in terms:
        positives[ids] += owner == query
        negatives[ids] += owner != query

    learned = np.zeros((2, len(roi)), np.float32)
    observed = np.zeros_like(positives)
    for name, query, ids, owner in terms:
        others = [views[f].embeddings[q] for f, q, *_ in terms if f != name]
        view = views[name]
        if not others or not len(ids):
            continue
        target = normalized(np.mean(others, axis=0))
        eligible = stable_background[ids] & (owner != query)
        rivals = np.bincount(owner[eligible], minlength=len(view.embeddings))
        rival_ids = np.flatnonzero(rivals >= 8)
        if not len(rival_ids):
            continue
        rival_ids = rival_ids[np.argsort(rivals[rival_ids])[-3:]]
        for layer, bank in enumerate((view.embeddings, view.embeddings[permutations[name]])):
            margin = bank @ target - (bank @ bank[rival_ids].T).max(axis=1)
            positive = margin[query]
            negative = np.average(margin[rival_ids], weights=rivals[rival_ids])
            separation = positive - negative
            if separation >= .05:
                center = .5*(positive+negative)
                learned[layer, ids] += np.clip((margin[owner]-center) / max(separation, .30), -1, 1)
        observed[ids] += 1
    return positives, negatives, learned / np.maximum(observed, 1)


def local_cut(base, known, core, free, unary, a, b, cost, graph, prior, *, protect_coverage=False):
    """Minimize one binary Potts energy, fixing all labels outside the band."""
    ids = np.flatnonzero(free)
    index = np.full(len(base), -1, np.int32)
    index[ids] = np.arange(len(ids))
    both = free[a] & free[b]
    one = free[a] ^ free[b]
    left, right = a[one].copy(), b[one].copy()
    swap = ~free[left]
    left[swap], right[swap] = right[swap], left[swap]
    # For edges into the fixed domain, fold the known endpoint into the terminal.
    terminal = unary[ids].astype(np.float64)
    np.add.at(terminal, index[left], cost[one]*(2*base[right].astype(np.int8)-1))
    source, sink = len(ids), len(ids) + 1
    u, v = index[a[both]], index[b[both]]
    nodes = np.arange(len(ids))
    weights = np.r_[cost[both], cost[both], np.maximum(terminal, 0), np.maximum(-terminal, 0)]
    capacity = csr_matrix((np.rint(8192*weights).astype(np.int64),
                           (np.r_[u,v,np.full(len(ids),source),nodes],
                            np.r_[v,u,nodes,np.full(len(ids),sink)])),
                          shape=(len(ids)+2,len(ids)+2))
    flow = maximum_flow(capacity, source, sink)
    remainder = capacity - flow.flow
    remainder.eliminate_zeros()
    reachable = breadth_first_order(remainder, source, directed=True, return_predecessors=False)
    hard = base.copy()
    hard[ids] = False
    hard[ids[reachable[reachable < len(ids)]]] = True
    hard = connected_prediction(graph, core, known, hard, .5)
    # A cut can isolate a stable piece through an editable bridge. Keep the original
    # connected shape if the proposal would implicitly discard any fixed foreground.
    if protect_coverage and np.any(base & ~free & ~hard):
        return base, prior

    # Local conditional energy margins are useful for recall sweeps; the cut remains authoritative.
    margin = unary.copy()
    np.add.at(margin, a, cost * (2*hard[b].astype(np.int8)-1))
    np.add.at(margin, b, cost * (2*hard[a].astype(np.int8)-1))
    soft = prior.copy()
    soft[free] = expit(4*margin[free])
    soft[hard] = np.maximum(soft[hard], .5)
    soft[known & ~hard] = np.minimum(soft[known & ~hard], np.nextafter(np.float32(.5), np.float32(0)))
    soft[~known] = np.nan
    return hard, soft


def fit_scene(scene, item, args, rng):
    path = args.base / f'{scene}_geometry.npz'
    (args.out/path.name).symlink_to(path.resolve())
    with np.load(path, allow_pickle=False) as data:
        xyz, edges = data['xyz'], data['edges']
    left, right = edges.T
    lengths = np.linalg.norm(xyz[left]-xyz[right],axis=1).clip(1e-6)
    views = {name:View.load(scene,name,len(xyz),args.projections,args.lseg,None)
             for name in item['frames']}
    labels = {name:owners(view) for name,view in views.items()}
    permutations = {name:rng.permutation(len(view.embeddings)) for name,view in views.items()}
    torch.cuda.reset_peak_memory_stats()
    pixels, placebo, barrier, stats = pixel_affinity(edges,lengths,views,labels,rng,args.batch_size)
    stats['cuda_peak_mib'] = torch.cuda.max_memory_allocated() / 2**20
    stats['cuda_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
    indexed = csr_matrix((np.tile(np.arange(len(edges), dtype=np.int32)+1, 2),
                          (np.r_[left,right],np.r_[right,left])), shape=(len(xyz),len(xyz)))
    folder = args.out/scene
    folder.mkdir()
    choices = []
    for row in item['candidates']:
        name = f"{row['candidate']}.npz"
        with np.load(args.base/scene/name,allow_pickle=False) as data:
            arrays = {key:data[key] for key in ('roi','core','known','anchor','hard_GrowEqual','soft_GrowEqual')}
        roi, core, known, base, prior = (arrays[k] for k in
                                          ('roi','core','known','hard_GrowEqual','soft_GrowEqual'))
        links = indexed[roi][:,roi]
        coo = triu(links, k=1).tocoo()
        edge_slots = coo.data - 1
        usable = known[coo.row] & known[coo.col]
        a,b,edge_slots = coo.row[usable],coo.col[usable],edge_slots[usable]
        mesh = csr_matrix((np.tile(lengths[edge_slots],2),(np.r_[a,b],np.r_[b,a])),
                           shape=(len(roi),len(roi)))
        crossing = base[a] != base[b]
        boundary = np.unique(np.r_[a[crossing],b[crossing]])
        distance = (dijkstra(mesh,directed=True,indices=boundary,min_only=True,limit=PARAMETERS['band_m'])
                    if len(boundary) else np.full(len(roi),np.inf))
        stable_out = known & ~base & (prior <= .10) & np.isfinite(distance)
        positive, negative, semantic = candidate_evidence(row,roi,stable_out,views,labels,permutations)
        free = known & ~core & np.isfinite(distance) & (positive > 0) & (negative > 0)
        touched = free[a] | free[b]
        slots = edge_slots[touched]
        u,v = a[touched],b[touched]
        strength = PARAMETERS['geometry_penalty'] * np.clip(.027/lengths[slots], .6, 1.4)
        votes = PARAMETERS['vote_strength'] * (2*np.nan_to_num(prior,nan=.5) - 1)
        anchor_bias = PARAMETERS['baseline_preference'] * (2*base.astype(np.int8) - 1)
        identity, fake_identity = PARAMETERS['odise_strength'] * semantic
        observations = dict(A=(0,1), B=(0,pixels[slots]), C=(identity,1), D=(identity,pixels[slots]),
                            ShuffleODISE=(fake_identity,pixels[slots]), ShuffleLSeg=(identity,placebo[slots]))
        # Preserve the full-view baseline exactly for the reference and uneditable candidates.
        baseline_soft = prior.copy()
        baseline_soft[base] = np.maximum(baseline_soft[base], .5)
        baseline_soft[known & ~base] = np.minimum(baseline_soft[known & ~base],
                                                 np.nextafter(np.float32(.5), np.float32(0)))
        arrays['soft_GrowEqual'] = baseline_soft
        arrays['editable'] = free
        arrays['uncertain'] = free & (np.abs(votes + identity) < .12)
        for arm,(region,edge) in observations.items():
            if free.any():
                hard, soft = local_cut(base,known,core,free,votes+anchor_bias+region,
                                       u,v,strength*edge,mesh,baseline_soft,
                                       protect_coverage=args.protect_coverage)
            else:
                hard,soft = base,baseline_soft
            arrays[f'hard_{arm}'] = hard
            arrays[f'soft_{arm}'] = soft
        info = dict(candidate=row['candidate'], free=int(free.sum()),
                    barrier=int((barrier[slots] > 0).sum()), odise=int(np.count_nonzero(identity[free])))
        info['edited'] = {arm:int(np.count_nonzero(arrays[f'hard_{arm}'] ^ arrays['hard_A']))
                          for arm in GROUPS[1:]}
        choices.append(info)
        np.savez_compressed(folder/name, **arrays)
    stats['candidates'] = choices
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','projections','lseg','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--scene', action='append')
    parser.add_argument('--protect-coverage', action='store_true')
    parser.add_argument('--batch-size', type=int, default=8192)
    args = parser.parse_args()
    if args.batch_size < 32:
        parser.error('--batch-size must be at least 32')
    if not torch.cuda.is_available():
        parser.error('A CUDA device is required for LSeg edge scoring')
    manifest = json.loads((args.base/'manifest.json').read_text())
    if args.scene:
        manifest['scenes'] = {scene:manifest['scenes'][scene] for scene in args.scene}
    manifest['mode'] = 'Full-view shape with CUDA LSeg affinities and local seeded mesh cuts'
    manifest['edge_parameters'] = dict(PARAMETERS, protect_coverage=args.protect_coverage)
    manifest['cuda'] = dict(torch=torch.__version__, runtime=torch.version.cuda,
                            name=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                            batch_size=args.batch_size)
    args.out.mkdir()
    start = time.monotonic()
    stats = {}
    for scene,item in manifest['scenes'].items():
        rng = np.random.default_rng(79281 + int(scene[5:9]))
        stats[scene] = fit_scene(scene,item,args,rng)
        print(scene,{k:v for k,v in stats[scene].items() if k != 'candidates'},flush=True)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.out/'edge-cut-diagnostics.json').write_text(json.dumps(dict(scenes=stats,seconds=time.monotonic()-start)))


if __name__ == '__main__':
    main()
