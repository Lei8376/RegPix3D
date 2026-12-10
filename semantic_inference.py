"""Confidence-weighted feature propagation and multi-orientation 3D inference."""
from collections import deque
import gc

import numpy as np
import point_transformer_v3 as ptv3
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn.functional import normalize

GRID = .02
BLOCK = 2048
RADIUS = .12
SURFACE_GRID = .08
SURFACE_RADIUS = .35
SURFACE_NEIGHBORS = 12
SEED = 114514
VOTES = 5


class Student(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.semantic = nn.Linear(backbone.feature_channels, 768)

    def encode(self, point):
        result = ptv3.upcast(self.backbone(point))
        if not torch.equal(result.grid_coord, point.grid_coord):
            raise ValueError('Sonata voxel order differs from its inverse map')
        return result.feat

    def project(self, features):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.semantic(features).float()


def partition(ids, xyz):
    axis = int(np.ptp(xyz[ids], axis=0).argmax())
    mid = len(ids) // 2
    order = np.argpartition(xyz[ids, axis], mid)
    return ids[order[:mid]], ids[order[mid:]]


def point_input(data, ids):
    return ptv3.prepare(*(data[k][ids] for k in ('coord', 'color', 'normal')),
                        preset='sonata', device='cuda', grid_size=GRID)


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def is_cuda_oom(error):
    return (isinstance(error, torch.cuda.OutOfMemoryError) or
            isinstance(error, torch.AcceleratorError) and 'out of memory' in str(error).lower())


def frozen_batches(model, data, thermal):
    pending = deque([np.arange(len(data['coord']))])
    while pending:
        ids = pending.popleft()
        thermal.check()
        point = inverse = features = None
        try:
            point, inverse = point_input(data, ids)
            features = model.encode(point)
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
            if not is_cuda_oom(error) or len(ids) < 2048:
                raise
            del point, inverse, features
            cleanup()
            left, right = partition(ids, data['coord'])
            pending.extendleft((right, left))
            continue
        yield ids, inverse, features
        del point, inverse, features

def relations(coords, normals, near):
    centers = near[:, 0]
    delta = coords[near] - coords[centers, None]
    normal_agreement = (normals[near] * normals[centers, None]).sum(2).abs().clamp(max=1)
    plane = torch.maximum((delta * normals[centers, None]).sum(2).abs(),
                          (delta * normals[near]).sum(2).abs())
    return torch.cat([delta / RADIUS, normal_agreement[:, :, None], plane[:, :, None] / RADIUS], dim=2)

def extract(student, data, thermal):
    inverse = np.empty(len(data['coord']), np.int64)
    chunks = []
    offset = 0
    for ids, sub_inverse, feature in frozen_batches(student, data, thermal):
        inverse[ids] = sub_inverse.cpu().numpy() + offset
        chunks.append(feature.float().cpu())
        offset += len(feature)
    return (torch.cat(chunks) if len(chunks) > 1 else chunks[0]), inverse

def wide_graph(data, selected=None):
    coords = data['coord']
    lattice = np.floor(coords / SURFACE_GRID).astype(np.int32)
    reps = np.unique(lattice, axis=0, return_index=True)[1]
    tree = cKDTree(coords[reps])
    regular = np.arange(len(coords)) if selected is None else selected
    distance, nn = tree.query(coords[regular], k=SURFACE_NEIGHBORS, distance_upper_bound=SURFACE_RADIUS, workers=4)
    valid = np.isfinite(distance) & (distance > .04)
    safe = np.where(valid, reps[np.minimum(nn, len(reps) - 1)], regular[:, None])
    xyz, normals = (torch.from_numpy(data[k]).cuda() for k in ('coord', 'normal'))
    for start in range(0, len(regular), BLOCK):
        block = slice(start, start + BLOCK)
        rows = torch.from_numpy(regular[block]).cuda()
        neighbors = torch.from_numpy(safe[block]).cuda()
        pair = torch.cat((rows[:, None], neighbors), 1)
        geom = relations(xyz, normals, pair)
        eligible = torch.from_numpy(valid[block]).cuda()
        eligible &= (geom[:, 1:, 3] >= .7) & (geom[:, 1:, 4] <= .04 / RADIUS)
        yield block, rows, neighbors, eligible

def sparse_average(neighbors, valid, columns, donor_weights=None):
    count=valid.sum(1)
    row_ptr=torch.cat((count.new_zeros(1),count.cumsum(0))).int()
    col=neighbors[valid].int()
    if donor_weights is None:
        values = count.clamp_min(1).reciprocal().repeat_interleave(count)
    else:
        weights = torch.where(valid, donor_weights[neighbors], 0.)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        values = weights[valid]
    graph=torch.sparse_csr_tensor(row_ptr,col,values,size=(len(count),columns),device=valid.device)
    return graph,count

def propagate(unit, geometry, point_weights=None):
    valid_edges=[]
    for p,near,passed in geometry:
        cosine=torch.bmm(unit[near],unit[p,:,None]).squeeze(2)
        valid=passed&(cosine>=.65)
        valid_edges.append(valid&(valid.sum(1,keepdim=True)>=2))
    valid=torch.cat(valid_edges)
    near=torch.cat([neighbors for _,neighbors,_ in geometry])
    donors=torch.unique(near[valid])
    if donors.numel()==0:
        return unit
    compact=torch.zeros(len(unit),dtype=torch.long,device=unit.device)
    compact[donors]=torch.arange(len(donors),device=unit.device)
    compact_near=compact[near]
    donor_weights = None if point_weights is None else point_weights[donors]
    local_graph,local_count=sparse_average(compact_near[donors],valid[donors],len(donors),donor_weights)
    local_anchor=torch.where(local_count[:,None]>=2,.2*unit[donors],unit[donors])
    # Only representative points can be read by later steps. Update just those
    # during the first three steps, then evaluate the same rule for all points.
    result=unit[donors]
    for _ in range(3):
        result=local_anchor+.8*torch.sparse.mm(local_graph,result)
    graph,count=sparse_average(compact_near,valid,len(donors),donor_weights)
    anchor=torch.where(count[:,None]>=2,.2*unit,unit)
    return normalize(anchor+.8*torch.sparse.mm(graph,result),dim=1)

def random_rotations(scene_index):
    rng = np.random.default_rng([SEED, scene_index])
    bounds = np.array([np.pi / 64, np.pi / 64, np.pi])
    axes = np.eye(3)
    for _ in range(VOTES):
        angles = rng.uniform(-bounds, bounds)
        individual = Rotation.from_rotvec(axes * angles[:, None]).as_matrix()
        a, b, c = rng.permutation(3)
        yield individual[a] @ individual[b] @ individual[c]

@torch.inference_mode()
def predict(student, data, banks, thermal, scene_index, fusion='select', steps=4, *, graph=None, confidence_head=None):
    if steps and graph is None:
        graph = [(p, j, valid) for _, p, j, valid in wide_graph(data)]
    best = {}
    total = None
    point_weights = None
    if steps and confidence_head is not None:
        latent, inverse = extract(student, data, thermal)
        confidence = torch.cat([confidence_head(part.cuda()).flatten().cpu() for part in latent.split(8192)])
        scores = confidence.numpy()[inverse]
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite point confidence')
        rank = torch.as_tensor((rankdata(scores)-.5)/len(scores), device='cuda', dtype=torch.float32)
        point_weights = .25 + .75 * rank
        del latent
    for rotation in random_rotations(scene_index):
        matrix = rotation.T.astype(np.float32)
        view = {**data, 'coord': data['coord'] @ matrix, 'normal': data['normal'] @ matrix}
        latent, inverse = extract(student, view, thermal)
        features = normalize(torch.cat([student.project(part.cuda()) for part in latent.split(8192)]),dim=1)
        vectors = features[torch.from_numpy(inverse).cuda()]
        if steps:
            vectors = propagate(vectors, graph, point_weights)
        del latent, features
        if fusion == 'mean':
            total = vectors if total is None else total.add_(vectors)
        else:
            for name, bank in banks.items():
                pairs = [(part @ bank.T).max(1) for part in vectors.split(16384)]
                score, label = (torch.cat(parts) for parts in zip(*pairs))
                if name in best:
                    previous_score, previous_label = best[name]
                    take = score > previous_score
                    score = torch.where(take, score, previous_score)
                    label = torch.where(take, label, previous_label)
                best[name] = score, label
    if fusion == 'mean':
        for name, bank in banks.items():
            pairs = [(normalize(part,dim=1) @ bank.T).max(1) for part in total.split(16384)]
            best[name] = tuple(torch.cat(parts) for parts in zip(*pairs))
    return best


def vote_between_branches(fused, point_labels, image_ids, image_labels, graph, classes):
    """Use neighbors to choose between the existing 3D and RGB-D candidates."""
    winners = []
    for centers, neighbors, valid in graph:
        votes = fused.new_zeros((len(centers), classes), dtype=torch.float32)
        votes.scatter_add_(1, fused[neighbors], valid.float())
        support, candidate = votes.max(1)
        consensus = (valid.sum(1) >= 3) & (support >= (2 / 3) * votes.sum(1))
        winners.append(torch.where(consensus, candidate, fused[centers]))

    candidate = torch.cat(winners)[image_ids]
    point_candidate = point_labels[image_ids]
    allowed = (point_candidate != image_labels) & (
        (candidate == point_candidate) | (candidate == image_labels)
    )
    output = fused.clone()
    output[image_ids[allowed]] = candidate[allowed]
    return output

