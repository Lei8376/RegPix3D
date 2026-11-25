"""RegPix3D pipeline helpers from instance expand graph."""

import numpy as np

from crossfit_layout import camera_folds

def viewpoint_clusters(scene, frames):
    ids=np.full(len(frames),-1,np.int32)
    for index,(_,verifying) in enumerate(camera_folds(scene,frames)):
        ids[verifying]=index
    return ids
