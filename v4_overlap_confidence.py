"""Confidence weights for the final pooled-A assignments."""

import numpy as np


COMPATIBLE_OVERLAP = .80
SINGLE_A = .65
CONFLICTING_OVERLAP = .38
OUTSIDE_A = .37


def overlap_confidence(membership_count, a_vertices, selection):
    """Use the same compatibility decisions that produce the final point features."""
    weights = np.full(len(membership_count), OUTSIDE_A, dtype=np.float32)
    shared = membership_count[a_vertices] > 1
    conflict = selection['conflict'] | selection['unresolved']
    weights[a_vertices[~shared]] = SINGLE_A
    weights[a_vertices[shared & ~conflict]] = COMPATIBLE_OVERLAP
    weights[a_vertices[shared & conflict]] = CONFLICTING_OVERLAP
    return weights
