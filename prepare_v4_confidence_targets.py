"""RegPix3D pipeline helpers from prepare v4 confidence targets."""

import numpy as np

def write_array(path, values):
    pending=path.with_suffix('.partial')
    with pending.open('wb') as f:
        np.save(f,values,allow_pickle=False)
    pending.replace(path)
