"""RegPix3D pipeline helpers from evaluate v4 semantic weights."""

import json

import numpy as np

from evaluate_v4_core_probe import load_frames

from evaluate_v4_point_semantics import region_observations

from evaluate_v4_threshold_sweep import keys, projected_masks

def inputs(stage, base, scene, *, prepared=None):
    if prepared is None:
        meta = json.loads((stage/'capture.json').read_text())
        frames = load_frames(stage, meta)
        with np.load(base/scene/'all_views/predictions.npz', allow_pickle=False) as z:
            data = dict(z)
        point_masks = None
    else:
        meta, frames, data, point_masks = prepared
    entries = keys(frames)
    np.testing.assert_array_equal(data['query_frame'], [frames[j].name for j, _ in entries])
    np.testing.assert_array_equal(data['query_index'], [q for _, q in entries])
    if len(data['points_offsets']) == 1:
        empty = np.empty(0, np.int32)
        return meta, frames, data, (empty, empty, empty.astype(np.float32)), empty, {}
    rows, pools, cores, shape = [
        np.split(data[name], data[name+'_offsets'][1:-1]) for name in ('points','pool','core','shape_points')
    ]
    ids = data['points']
    support = np.bincount(ids, minlength=meta['vertices'])
    strong = np.repeat(data['confidence'] == 'strong', np.diff(data['points_offsets']))
    core = np.concatenate([np.isin(p, c) for p,c in zip(rows, cores)]) & strong
    added = np.concatenate([~np.isin(p, g) for p,g in zip(rows, shape)])
    kind = np.select([core, strong & ~added, added], [3, 2, 0], default=1)
    buckets = {'all': np.ones(len(ids), bool),
               'core': core, 'lseg_added': added,
               'strong_retained': (kind == 2), 'weak_retained': (kind == 1),
               'unique_A': support[ids] == 1, 'multiple_A': support[ids] > 1}
    sizes = np.repeat(np.diff(data['points_offsets']), np.diff(data['points_offsets']))
    buckets.update(small_A=sizes<100, mid_A=(sizes>=100)&(sizes<1000), large_A=sizes>=1000)
    observation = region_observations(rows, pools, projected_masks(frames, entries) if point_masks is None else point_masks,
                                      np.asarray([frames[j].camera for j, _ in entries]))
    return meta, frames, data, observation, kind, buckets
