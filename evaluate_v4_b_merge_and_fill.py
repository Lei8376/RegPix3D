"""RegPix3D pipeline helpers from evaluate v4 b merge and fill."""

import numpy as np

from scipy.sparse import csr_matrix

def mesh_distances(graph,xyz):
    g = graph.tocoo()
    lengths = np.linalg.norm(xyz[g.row]-xyz[g.col],axis=1)
    return csr_matrix((np.maximum(lengths,1e-6),(g.row,g.col)),shape=g.shape)
