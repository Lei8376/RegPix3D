"""Build and read an optional, bitwise-exact index of V4 teacher features."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from sonata_full_data import save_json, scenes_for


VERSION = 1
WIDTH = 768
GIB = 2**30
BLOCK = 4096
CACHE_ERRORS = (OSError, ValueError, KeyError, EOFError, BadZipFile)


class IndexedField:
    def __init__(self, vectors, inverse):
        self.vectors = vectors
        self.inverse = inverse
        self.shape = (len(inverse), vectors.shape[1])
        self.dtype = vectors.dtype

    def __getitem__(self, rows):
        return self.vectors[self.inverse[rows]]


def source_identity(path):
    source = path.resolve(strict=True)
    info = source.stat()
    return json.dumps((VERSION, str(source), info.st_size, info.st_mtime_ns))


def read_indexed_field(index_path, source):
    """Return None when the dense file should be read instead."""
    try:
        with np.load(index_path, allow_pickle=False) as archive:
            if archive['source'].item() != source_identity(source):
                return None
            vectors = archive['vectors']
            inverse = archive['inverse']
        if (vectors.ndim != 2 or vectors.shape[1] != WIDTH or vectors.dtype != np.float32
                or inverse.ndim != 1 or inverse.dtype != np.uint32
                or not len(vectors) or inverse.max(initial=0) >= len(vectors)):
            return None
    except CACHE_ERRORS:
        return None
    return IndexedField(vectors, inverse)


def encode(array):
    # The sparse fingerprint only groups possible duplicates. Compare every
    # FP32 bit, and keep a separate row for any fingerprint collision.
    fingerprint = np.ascontiguousarray(array[:, ::96]).view('V32').ravel()
    _, first, inverse = np.unique(fingerprint, return_index=True, return_inverse=True)
    collisions = []
    for start in range(0, len(array), BLOCK):
        region = slice(start, start + BLOCK)
        original = array[region].view(np.uint32)
        representative = array[first[inverse[region]]].view(np.uint32)
        collisions.append(start + np.flatnonzero(np.any(original != representative, axis=1)))
    tail = np.concatenate(collisions)
    inverse[tail] = np.arange(len(first), len(first) + len(tail))
    return array[np.r_[first, tail]], inverse.astype(np.uint32)


def verify_index(path, source, array):
    field = read_indexed_field(path, source)
    if field is None or field.shape != array.shape:
        raise ValueError(f'Invalid output index for {source}')
    for start in range(0, len(array), BLOCK):
        region = slice(start, start + BLOCK)
        if not np.array_equal(field[region].view(np.uint32), array[region].view(np.uint32)):
            raise ValueError(f'Nonidentical indexed features for {source} at {start}')


def pack(source, volumes, entry, point_count):
    identity = source_identity(source)
    array = np.load(source, allow_pickle=False)
    if array.shape != (point_count, WIDTH) or array.dtype != np.float32:
        raise ValueError(f'Unexpected V4 feature shape or dtype in {source}')
    vectors, inverse = encode(array)
    required = vectors.nbytes + inverse.nbytes + 8192
    for folder, reserve in volumes:
        if shutil.disk_usage(folder).free < reserve + required:
            continue
        destination = folder / entry.name
        temp = NamedTemporaryFile(dir=folder, prefix=f'.{entry.stem}-', suffix='.part',
                                  delete=False)
        temporary = Path(temp.name)
        try:
            with temp:
                np.savez(temp, source=identity, vectors=vectors, inverse=inverse)
                temp.flush()
                os.fsync(temp.fileno())
            del vectors, inverse
            verify_index(temporary, source, array)
            temporary.replace(destination)
            link_temp = entry.with_suffix('.part')
            link_temp.unlink(missing_ok=True)
            link_temp.symlink_to(destination)
            link_temp.replace(entry)
        finally:
            temporary.unlink(missing_ok=True)
        return destination.stat().st_size
    raise OSError(f'No index volume has {required} free bytes above its reserve')


def valid_entry(entry, source):
    try:
        with np.load(entry, allow_pickle=False) as archive:
            return archive['source'].item() == source_identity(source)
    except CACHE_ERRORS:
        return False


def build(args):
    export = args.export.resolve()
    status = json.loads((export / 'status.json').read_bytes())
    plan = json.loads((export / 'plan.json').read_bytes())
    train = scenes_for('train')
    if (status['phase'] != 'completed' or plan['scenes'] != train
            or status['completed'] != len(train)):
        raise ValueError('Expected a complete V4 export of the official training split')
    requested = set(args.scene or train)
    if requested.difference(train):
        raise ValueError('The requested index contains a scene outside the training split')
    sources = {scene: (export / 'targets' / scene / 'new-f3d.npy').resolve(strict=True)
               for scene in requested}
    order = sorted(sources, key=lambda scene: (
        str(sources[scene]).startswith('/data/'), -plan['counts'][scene], scene))
    volumes = []
    for path, reserve in args.volume:
        folder = Path(path).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        volumes.append((folder, int(reserve) * GIB))
    if any(reserve < 0 for _, reserve in volumes):
        raise ValueError('Disk reserves must be nonnegative')
    index = args.out.resolve()
    entries = index / 'scenes'
    entries.mkdir(parents=True, exist_ok=True)
    with (index / 'builder.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_build(index, entries, order, sources, plan['counts'], volumes)


def run_build(index, entries, order, sources, counts, volumes):
    total_bytes = completed = 0
    state = dict(phase='indexing', completed=completed, total=len(order))
    save_json(index / 'status.json', state)
    try:
        for scene in order:
            entry = entries / f'{scene}.npz'
            source = sources[scene]
            if valid_entry(entry, source):
                total_bytes += entry.stat().st_size
            else:
                total_bytes += pack(source, volumes, entry, counts[scene])
            completed += 1
            save_json(index / 'status.json', dict(state, scene=scene, completed=completed,
                                                  bytes=total_bytes))
    except Exception as error:
        save_json(index / 'status.json', dict(state, phase='failed', scene=scene, completed=completed,
                                              bytes=total_bytes, error=str(error)))
        raise
    save_json(index / 'status.json', dict(state, phase='completed', completed=completed,
                                          bytes=total_bytes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--volume', nargs=2, action='append', required=True,
                        metavar=('DIRECTORY', 'RESERVE_GIB'))
    parser.add_argument('--scene', action='append', help='Build selected training scenes only')
    build(parser.parse_args())


if __name__ == '__main__':
    main()
