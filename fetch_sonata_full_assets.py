"""Stage missing ScanNet mesh and calibration assets in a resumable local cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import subprocess

from audit_sonata_full_inputs import RAW
from project import SCANNET, scan_calibration

BASE = 'https://kaldir.vc.in.tum.de/scannet'
PILOT = Path('student-pilot')
WIN_CURL = Path('/mnt/c/Windows/System32/curl.exe')
VAL_SUFFIXES = ('_vh_clean_2.labels.ply', '.aggregation.json', '_vh_clean_2.0.010000.segs.json')


def atomic_copy(source, target):
    tmp = target.with_suffix(target.suffix + '.part')
    shutil.copyfile(source, tmp)
    tmp.replace(target)


def transfer(scene, filename, out, header=False, releases=('v2', 'v1')):
    tmp = out.with_suffix(out.suffix + '.part')
    failures = []
    for release in releases:
        if header and release == 'v2':
            continue
        request = ['--ipv4', '--fail', '--silent', '--show-error', '--location', '--connect-timeout', '6',
                   '--max-time', '75']
        if header:
            request += ['--range', '0-511', '--max-filesize', '512']
        url = f'{BASE}/{release}/scans/{scene}/{filename}'
        clients = (str(WIN_CURL), 'curl') if WIN_CURL.is_file() else ('curl',)
        for client in clients:
            for _ in range(2):
                # Restart from an empty file: curl cannot rewind redirected stdout on retry.
                with tmp.open('wb') as f:
                    p = subprocess.run([client, *request, url], stdout=f, stderr=subprocess.PIPE)
                if p.returncode == 0:
                    break
                failures.append(p.stderr.decode(errors='replace').strip())
                if b'404' in p.stderr:
                    break
            if p.returncode == 0 or b'404' in p.stderr:
                break
        if p.returncode:
            continue
        if header:
            if tmp.stat().st_size != 512:
                raise ValueError(f'{scene}: wrong header size')
            scan_calibration(tmp, (320, 240))
        elif filename.endswith('.json'):
            with tmp.open() as f:
                json.load(f)
        else:
            with tmp.open('rb') as f:
                if f.readline().strip() != b'ply':
                    raise ValueError(f'{scene}: invalid mesh signature')
        tmp.replace(out)
        return release
    raise RuntimeError(f'{scene}: {filename}: ' + ' | '.join(failures))


def prepare(split, scene, root):
    folder = {'teacher-train-gt': 'train-eval', 'teacher-val-headers': 'val'}.get(split, split)
    path = root / folder / scene
    path.mkdir(parents=True, exist_ok=True)
    if split == 'teacher-train-gt':
        for suffix in VAL_SUFFIXES[1:]:
            target = path / f'{scene}{suffix}'
            if not target.is_file():
                transfer(scene, target.name, target, releases=('v2',))
    elif split in ('train', 'teacher-val-headers'):
        h = path / f'{scene}.sens-header'
        if not h.exists():
            local = PILOT / 'header' / scene / h.name
            if local.is_file():
                atomic_copy(local, h)
            else:
                transfer(scene, f'{scene}.sens', h, header=True)
        if split == 'teacher-val-headers':
            return scene
        p = path / f'{scene}_vh_clean_2.ply'
        local_mesh = RAW / scene / f'{scene}_vh_clean_2.labels.ply'
        if not p.exists() and not local_mesh.is_file():
            transfer(scene, p.name, p)
    else:
        for suffix in VAL_SUFFIXES:
            p = path / f'{scene}{suffix}'
            if p.exists():
                continue
            local = Path('mesh') / scene / p.name
            if not local.is_file() and suffix.endswith('.ply'):
                local = RAW / scene / p.name
            if local.is_file():
                atomic_copy(local, p)
            else:
                transfer(scene, p.name, p)
    return scene


def split_scenes(split):
    return (SCANNET / 'scannet_3d' / f'scannetv2_{split}.txt').read_text().split()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='RegPix3D asset cache root')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--split', choices=('train', 'val', 'teacher-train-gt', 'teacher-val-headers'))
    p.add_argument('--scenes', nargs='+')
    a = p.parse_args()
    sets = {s: split_scenes(s) for s in ('train', 'val')}
    sets.update({'teacher-train-gt': sets['train'], 'teacher-val-headers': sets['val']})
    splits = (a.split,) if a.split else ('train', 'val')
    if a.scenes and not set(a.scenes) <= set().union(*(sets[s] for s in splits)):
        p.error('requested scenes must be in the selected official splits')
    queue = [(s, name) for s in splits for name in sets[s] if not a.scenes or name in a.scenes]
    pilot_list = PILOT / 'train-scenes.txt'
    pilot = set(pilot_list.read_text().split()) if pilot_list.is_file() else set()
    queue.sort(key=lambda row: (row[0] != 'val', row[1] not in pilot, row[1]))
    failed = []
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        pending = {executor.submit(prepare, s, name, a.root / 'assets'): (s, name) for s, name in queue}
        for index, f in enumerate(as_completed(pending), 1):
            split, scene = pending[f]
            try:
                f.result()
            except Exception as exc:
                failed.append((split, scene))
                print(f'ERROR {index}/{len(queue)} {split} {scene} {exc}', flush=True)
            else:
                print(f'{index}/{len(queue)} {split} {scene}', flush=True)
    if failed:
        raise SystemExit(f'{len(failed)} scenes require another download attempt: {failed}')


if __name__ == '__main__':
    main()
