"""RegPix3D pipeline helpers from crossfit layout."""

import numpy as np

from scipy.cluster.hierarchy import fcluster, linkage

from project import SCANNET

CONFIG = dict(camera_clusters=6, pose_rotation_scale=.60, patch_m=.12, minimum_patch=8,
              exterior_m=.24, coplanar_m=.025, text_margin=.008, native_match=.70,
              minimum_visible_fraction=.35, lseg_cut=.58, odise_cut=.48, joint_cut=.30,
              preserve_cut=.50, ambiguity_cut=.35)

def camera_folds(scene, frames):
    if len(frames)==1:
        return [(np.empty(0,dtype=int),np.array([0]))]
    poses = np.stack([np.loadtxt(SCANNET/'scannet_2d'/scene/'pose'/f'{frame}.txt')
                      for frame in frames])
    features = np.column_stack((poses[:, :3, 3], CONFIG['pose_rotation_scale']*poses[:, :3, 2]))
    group = fcluster(linkage(features, method='ward'), t=CONFIG['camera_clusters'], criterion='maxclust')
    return [(np.flatnonzero(group != k),np.flatnonzero(group == k)) for k in np.unique(group)]
