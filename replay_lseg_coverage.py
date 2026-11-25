"""RegPix3D pipeline helpers from replay lseg coverage."""

import numpy as np

def project_both(xyz, pose, depth, depth_intrinsic, rgb_intrinsic, *, with_error=False):
    width, height = depth.shape[::-1]
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    vertices = np.flatnonzero(camera[:, 2] > 0)
    points = camera[vertices]
    z = points[:, 2]
    uv_depth = (points @ depth_intrinsic.T)[:, :2] / z[:, None]
    uv_rgb = (points @ rgb_intrinsic.T)[:, :2] / z[:, None]
    edge = np.array([width - 1, height - 1])
    inside = ((uv_depth >= 0) & (uv_depth <= edge) &
              (uv_rgb >= 0) & (uv_rgb <= edge)).all(axis=1)
    vertices, uv_rgb, uv_depth, z = [x[inside] for x in (vertices, uv_rgb, uv_depth, z)]
    ud, vd = np.rint(uv_depth).astype(np.int32).T
    measured = depth[vd, ud]
    error = np.abs(measured - z)
    strict = (measured > 0) & (error <= .05)
    rgb_pixel = np.rint(uv_rgb)
    inset = ((rgb_pixel >= 10) & (rgb_pixel <= edge - 10)).all(axis=1)
    relative = (measured > 0) & (error <= .25 * measured) & inset
    keep = strict | relative
    projection = vertices[keep], uv_rgb[keep], strict[keep], relative[keep]
    return (*projection, error[keep]) if with_error else projection
