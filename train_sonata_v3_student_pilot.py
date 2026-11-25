"""RegPix3D pipeline helpers from train sonata v3 student pilot."""

from collections import deque

import json

import time

import numpy as np

import point_transformer_v3 as ptv3

import torch

from torch import nn

from torch.nn import functional as F

from sonata_full_data import save_json

from train_sonata_v1_masks import cleanup, counts, metrics, partition, point_input

VOCABS = ('20', '200')

SEMANTIC_SAMPLES = 16384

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

def sample(values, count, rng):
    return values if len(values) <= count else rng.choice(values, count, replace=False)

def predict(model, data, banks, thermal):
    from train_sonata_v1_masks import is_cuda_oom

    n = len(data['coord'])
    prediction = {key:np.full(n,-1,np.int16) for key in banks}
    pending = deque([np.arange(n)])
    while pending:
        ids = pending.popleft()
        thermal.check()
        point = inverse = feature = None
        try:
            point, inverse = point_input(data, ids)
            feature = model.project(model.encode(point))
            for name, queries in banks.items():
                index = (feature @ queries.T).argmax(1).short()
                prediction[name][ids] = index[inverse].cpu().numpy()
            continue
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
            if not is_cuda_oom(error) or len(ids)<2048:
                raise
            print(f'Validation CUDA OOM at {len(ids)} points; retrying split shards', flush=True)
        finally:
            del point, inverse, feature
        cleanup()
        left, right = partition(ids, data['coord'])
        pending.extendleft((right,left))
    if any((z<0).any() for z in prediction.values()):
        raise ValueError('Validation did not cover all points')
    return prediction

@torch.inference_mode()
def evaluate(model, validation, banks, subsets, thermal, out, epoch, *, boundary_masks=None,
             image_readout=None):
    model.eval()
    start = time.monotonic()
    report = dict(epoch=epoch, split='official val', per_scene={})
    pooled = {n: np.zeros((3,int(n)),np.int64) for n in VOCABS}
    if boundary_masks is not None:
        near_boundary = {n: np.zeros_like(pooled[n]) for n in VOCABS}
    if image_readout is not None:
        from evaluate_sonata_v3_view_selection import point_prediction, student_readout

        normalized = {n: F.normalize(query, dim=1) for n, query in banks.items()}
        extra = {name: {n: np.zeros_like(pooled[n]) for n in VOCABS}
                 for name in ('pointcloud_cosine', 'rgbd_point_select')}
        extra_boundary = {name: {n: np.zeros_like(pooled[n]) for n in VOCABS} for name in extra}
        selected = {n: 0 for n in VOCABS}
        covered = {n: 0 for n in VOCABS}
        frames = 0
        report['point_selection_per_scene'] = {}
    for scene, data in validation.items():
        if image_readout is None:
            common = banks if 'coord200' not in data else {'20':banks['20']}
            prediction = predict(model, data, common, thermal)
            if 'coord200' in data:
                separate = {k:data[k+'200'] for k in ('coord','color','normal')}
                prediction.update(predict(model,separate,{'200':banks['200']},thermal))
        else:
            if 'coord200' in data:
                raise ValueError(f'{scene}: image readout requires shared val vertex ordering')
            readout = student_readout(model, data, banks, normalized, thermal)
            prediction = {n: readout[n][0] for n in VOCABS}
            report['point_selection_per_scene'][scene] = scene_metrics = {}
            with np.load(image_readout/f'{scene}.npz', allow_pickle=False) as image:
                ids = image['f3d_idx']
                if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or
                    (ids.size and (ids[0] < 0 or ids[-1] >= len(data['coord']) or np.any(np.diff(ids) <= 0)))):
                    raise ValueError(f'{scene}: image readout vertex indices are invalid')
                frames += len(image['frames'])
                for n in VOCABS:
                    _, labels, confidence = readout[n]
                    rgb_labels = image['label'+n]
                    delta = image['confidence'+n] - confidence[ids]
                    if (rgb_labels.shape != ids.shape or delta.shape != ids.shape or
                        not np.isfinite(delta).all() or np.any((rgb_labels < 0) | (rgb_labels >= int(n)))):
                        raise ValueError(f'{scene}: ScanNet{n} image readout scores are invalid')
                    choose_image = delta > 0
                    truth = data['truth'+n]
                    valid = truth[ids] >= 0
                    selected[n] += int(np.count_nonzero(choose_image & valid))
                    covered[n] += int(np.count_nonzero(valid))
                    combined = point_prediction(labels, ids, rgb_labels, choose_image)
                    scene_metrics[n] = {}
                    for name, pred in (('pointcloud_cosine', labels), ('rgbd_point_select', combined)):
                        row = counts(pred, truth, int(n))
                        extra[name][n] += row
                        scene_metrics[n][name] = row.tolist()
                        if boundary_masks is not None:
                            use = boundary_masks[scene][n]
                            extra_boundary[name][n] += counts(pred[use], truth[use], int(n))
        row = {n:counts(prediction[n],data['truth'+n],int(n)) for n in VOCABS}
        for n in VOCABS:
            pooled[n] += row[n]
            if boundary_masks is not None:
                use = boundary_masks[scene][n]
                near_boundary[n] += counts(prediction[n][use], data['truth'+n][use], int(n))
        report['per_scene'][scene] = {n:v.tolist() for n,v in row.items()}
    report.update(scenes=len(validation), score={n:{g:metrics(pooled[n],m) for g,m in groups.items()}
        for n,groups in subsets.items()}, seconds=time.monotonic()-start)
    if boundary_masks is not None:
        report['boundary_score'] = {n:{g:metrics(near_boundary[n], m) for g,m in groups.items()}
                                    for n,groups in subsets.items()}
    if image_readout is not None:
        report['inference_scores'] = {
            name: {n: {g: metrics(totals[n], m) for g, m in groups.items()} for n, groups in subsets.items()}
            for name, totals in extra.items()}
        if boundary_masks is not None:
            report['inference_boundary_scores'] = {
                name: {n: {g: metrics(totals[n], m) for g, m in groups.items()} for n, groups in subsets.items()}
                for name, totals in extra_boundary.items()}
        report['point_selection'] = dict(frames=frames, image_readout=str(image_readout),
                                         image_covered_labeled=covered, image_selected_labeled=selected,
                                         rule='select higher top cosine; ties and uncovered points use point cloud')
    save_json(out/f'eval-epoch-{epoch:04d}.json', report)
    log = dict(epoch=epoch, validation=report['score'], seconds=report['seconds'])
    if image_readout is not None:
        log['inference_scores'] = report['inference_scores']
    print(json.dumps(log), flush=True)
    model.train()
    return report
