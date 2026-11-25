"""RegPix3D pipeline helpers from evaluate sonata v3 view selection."""

from collections import deque

import numpy as np

import torch

from torch.nn import functional as F

def cosine_readout(features, queries):
    values, indices = (F.normalize(features.float(), dim=1) @ queries.T).max(1)
    return indices.short().cpu().numpy(), values.cpu().numpy()

@torch.inference_mode()
def student_readout(model, data, banks, normalized, thermal):
    from train_sonata_v1_masks import cleanup, is_cuda_oom, partition, point_input

    n = len(data['coord'])
    result = {key: (np.empty(n, np.int16), np.empty(n, np.int16), np.empty(n, np.float32)) for key in banks}
    pending = deque([np.arange(n)])
    while pending:
        ids = pending.popleft()
        thermal.check()
        point = inverse = features = None
        try:
            point, inverse = point_input(data, ids)
            features = model.project(model.encode(point))
            inverse_cpu = inverse.cpu().numpy()
            for key, query in banks.items():
                original, labels, confidence = result[key]
                original[ids] = (features @ query.T).argmax(1).short().cpu().numpy()[inverse_cpu]
                rows, values = cosine_readout(features, normalized[key])
                labels[ids] = rows[inverse_cpu]
                confidence[ids] = values[inverse_cpu]
            continue
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as error:
            if not is_cuda_oom(error) or len(ids) < 2048:
                raise
            print(f'Validation CUDA OOM at {len(ids)} points; retrying split shards', flush=True)
        finally:
            del point, inverse, features
        cleanup()
        left, right = partition(ids, data['coord'])
        pending.extendleft((right, left))
    return result

def point_prediction(labels, ids, image_labels, choose_image):
    prediction = labels.copy()
    prediction[ids[choose_image]] = image_labels[choose_image]
    return prediction
