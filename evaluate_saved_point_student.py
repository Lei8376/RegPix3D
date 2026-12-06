"""Run the canonical single-orientation validation on a saved point student."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sonata_full_data import ThermalGuard, split_lists
from train_sonata_v3_student_pilot import Student, evaluate
from train_v4_confidence_pilot import load_student_state
from train_v4_student import ValidationScenes, initialize_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--out', type=Path, help='Save the evaluation in a separate directory.')
    parser.add_argument('--manifest', type=Path, help='Evaluate a fixed official val subset.')
    args = parser.parse_args()
    output = args.out or args.run
    settings = json.loads((args.run / 'settings.json').read_text())
    if settings['val'] != split_lists()['val'] or settings.get('validation_boundaries'):
        raise ValueError('This evaluator expects the full official single-orientation validation configuration')
    validation = settings['val']
    if args.manifest:
        validation = json.loads(args.manifest.read_text())['scenes']
        if not validation or len(validation) != len(set(validation)) or not set(validation) <= set(settings['val']):
            raise ValueError('The manifest must contain unique official validation scenes')
    checkpoint = Path(settings['checkpoints']) / f'epoch-{args.epoch:04d}.pth'
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
    if state['epoch'] != args.epoch or state.get('frozen_backbone_sha256') is not None:
        raise ValueError('Expected the requested full student checkpoint')

    torch.set_num_threads(2)
    student = initialize_student(Path(settings['weights']), False, Student)
    load_student_state(state, student)
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    del state
    inputs = Path(settings['inputs'])
    with np.load(inputs / 'inputs/joint-projection.npz', allow_pickle=False) as data:
        query = torch.as_tensor(data['query'], device='cuda').float()
    banks = {'20': query[:20], '200': query[20:]}
    subsets = {n: {'all': np.ones(int(n), dtype=bool)} for n in banks}
    with np.load(inputs / 'inputs/eval-text-banks.npz', allow_pickle=False) as data:
        subsets['200'].update({g: data[g] for g in ('head', 'common', 'tail')})
    evaluate(student, ValidationScenes(inputs / 'validation', validation), banks, subsets,
             ThermalGuard(), output, args.epoch)


if __name__ == '__main__':
    main()
