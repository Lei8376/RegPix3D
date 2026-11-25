"""RegPix3D pipeline helpers from audit mesh."""

import numpy as np

def load_labeled_mesh(path):
    vertex_dtype = np.dtype([('xyz','<f4',(3,)),('rgba','u1',(4,)),('label','<u2')])
    face_dtype = np.dtype([('size','u1'),('indices','<i4',(3,))])
    with path.open('rb') as f:
        header = []
        for line in f:
            header.append(line.decode('ascii').strip())
            if header[-1] == 'end_header':
                break
        props = [
            'property float x','property float y','property float z','property uchar red',
            'property uchar green','property uchar blue','property uchar alpha','property ushort label',
            'property list uchar int vertex_indices',
        ]
        if header[:2] != ['ply','format binary_little_endian 1.0'] or [
                line for line in header if line.startswith('property ')] != props:
            raise ValueError(f'Unexpected ScanNet PLY schema: {path}')
        counts = {name:int(count) for _, name, count in
                  (line.split() for line in header if line.startswith('element '))}
        v = np.fromfile(f, vertex_dtype, counts['vertex'])
        faces = np.fromfile(f, face_dtype, counts['face'])
        if len(v)!=counts['vertex'] or len(faces)!=counts['face'] or f.read(1):
            raise ValueError('PLY payload length disagrees with header')
        if not (faces['size'] == 3).all() or faces['indices'].min() < 0 or faces['indices'].max() >= len(v):
            raise ValueError('Invalid mesh faces')
    return v, faces['indices']
