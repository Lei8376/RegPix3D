"""RegPix3D pipeline helpers from evaluate v4 threshold sweep."""

from collections import defaultdict

from dataclasses import dataclass

import json

from pathlib import Path

import numpy as np

from evaluate_v4_core_probe import MIN_OVERLAP, load_frames, normalized, select_anchors

from project_paths import V3_ROOT

@dataclass(frozen=True)
class Recipe:
    source: str
    cover: float | None
    part: float | None
    semantic: str
    cut: float | None
    anchor_cover: float | None = None

def load_scene(stage, scene, plan, *, inputs_root=V3_ROOT):
    evidence = stage/scene
    manifest = json.loads((evidence/'capture.json').read_text())
    split = manifest['split']
    with np.load(evidence/'mesh.npz',allow_pickle=False) as data:
        xyz = data['xyz']
    reference = inputs_root/'geometry/train' if split=='train' else inputs_root/'validation'
    with np.load(reference/f'{scene}.npz',allow_pickle=False) as data:
        np.testing.assert_array_equal(xyz,data['coord'])
    frames = load_frames(evidence,manifest)
    anchors = select_anchors(frames,plan['anchor_seed'],plan['anchors'])
    seen = np.zeros(len(xyz),bool)
    for frame in frames:
        seen[frame.ids] = True
    return evidence,manifest,xyz,frames,anchors,seen

def keys(frames):
    return [(i,q) for i, frame in enumerate(frames) for q in range(len(frame.masks))]

def projected_masks(frames, entries):
    return [np.sort(frames[i].ids[frames[i].masks[q]]) for i,q in entries]

def feature_references(frames,entries,anchor,strong):
    i,q = anchor
    by_cam = defaultdict(list)
    by_cam[frames[i].camera].append(frames[i].embeddings[q])
    for x in strong:
        j,k = entries[x]
        by_cam[frames[j].camera].append(frames[j].embeddings[k])
    return {c:normalized(np.mean(e,axis=0)) for c,e in by_cam.items()}

def mask_measurements(frames,reference,feature_refs):
    hits,covers,parts,cosines,margins = [],[],[],[],[]
    for view in frames:
        local = reference[view.ids]
        inter = view.masks[:,local].sum(axis=1)
        size = view.masks.sum(axis=1)
        coverage = inter/max(1,local.sum())
        part = inter/np.maximum(size,1)
        others = [v for c,v in feature_refs.items() if c!=view.camera]
        cosine = (view.embeddings@normalized(np.mean(others,axis=0)) if others
                  else np.full(len(size),np.nan))
        rivals = (coverage<.15)&(part<.15)&(size>=MIN_OVERLAP)
        margin = cosine - np.quantile(cosine[rivals],.8) if rivals.any() else np.full(len(size),np.nan)
        for collector,values in zip((hits,covers,parts,cosines,margins),(inter,coverage,part,cosine,margin)):
            collector.extend(values)
    return tuple(np.asarray(x) for x in (hits,covers,parts,cosines,margins))

def retrieve(arm,measurement,preserved):
    hits,cover,part,cosine,margin = measurement
    geometry = cover >= arm.cover if arm.cover is not None else np.zeros(len(cover),bool)
    if arm.part is not None:
        geometry |= part >= arm.part
    chosen = (hits>=MIN_OVERLAP)&geometry
    if arm.semantic!='off':
        score = cosine if arm.semantic=='cosine' else margin
        # Geometry stays available when an independent semantic comparison is missing.
        chosen &= ~np.isfinite(score)|(score>=arm.cut)
    return np.union1d(np.flatnonzero(chosen),preserved)
