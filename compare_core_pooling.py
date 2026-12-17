"""Replay the original and revised core references on identical ODISE anchors."""

import argparse
import json
import tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from torch.nn.functional import normalize
import v7_target_pipeline as engine
from evaluate_v4_core_probe import load_frames
from evaluate_f3d_semantic_visibility import JointCalibration
from evaluate_v4_all_view_anchors import SceneAnchors
from evaluate_v4_odise_point_and_surface import local_surface_graph
from v4_outside_A_decay import apply_A_decay
from evaluate_v4_A_pool_and_overlap import teacher_terms, COARSE, FINE
import evaluate_v4_A_pool_and_overlap as pool
from evaluate_v4_point_selection import evidence_for_points, component_mask
import evaluate_v4_semantic_weights as sw


def assign(l, o, odise_share=0.65, threshold=0.04):
    if not 0 <= odise_share <= 1:
        raise ValueError(odise_share)
    l, o = normalize(l, dim=-1), normalize(o, dim=-1)
    agree = (l * o).sum(-1, keepdim=True) >= threshold
    return torch.where(
        agree, normalize((1 - odise_share) * l + odise_share * o, dim=-1), o
    )


def coarse_axes(basis, rank):
    ix = np.where(np.linalg.norm(basis[:1536, :rank], axis=0) > 0.99)[0]
    assert len(ix) == 19 and np.linalg.norm(basis[1536:, ix]) < 1e-3
    return ix


def capture_direct(ctx, source, joint, proj):
    raw, hits, _ = source
    axes = coarse_axes(proj["basis"], int(proj["rank"]))
    pos = np.flatnonzero(hits >= 2)
    index = []
    vec = []
    cos = []
    cameras = np.zeros(len(hits), np.int32)
    for camera in set(f.camera for f in ctx["frames"]):
        v = np.zeros(len(hits), bool)
        for f in ctx["frames"]:
            if f.camera == camera:
                v[f.ids[f.query >= 0]] = True
        cameras += v
    for lo in range(0, len(pos), 4096):
        ix = pos[lo : lo + 4096]
        a, b = raw[ix].split((768, 256), 1)
        l, c, f = joint.terms(
            ctx["pixel"][ix],
            normalize(a),
            normalize(b),
            torch.ones(len(ix), device="cuda", dtype=torch.bool),
        )
        o = COARSE * c + FINE * f
        sim = (normalize(l[:, axes]) * normalize(o[:, axes])).sum(1)
        take = sim > 0.45
        cos.append(sim[take].cpu().numpy())
        index.append(ix[take.cpu().numpy()])
        vec.append(o[take][:, axes].cpu())
    if not index:
        return pos, torch.empty((0, len(axes))), np.empty(0), axes, cameras
    return np.concatenate(index), torch.cat(vec), np.concatenate(cos), axes, cameras


def apply_protected(field, selected):
    ids, v, axes = selected
    for lo in range(0, len(ids), 8192):
        rows = ids[lo : lo + 8192, None]
        old = field[rows, axes]
        field[rows, axes] = normalize(v[lo : lo + 8192].to(field.device)) * old.norm(
            dim=1, keepdim=True
        )
    return field


obs = sw.region_observations


def indexed_obs(*args, **kw):
    ids, q, w = obs(*args, **kw)
    print("point-mask observations", len(ids), flush=True)
    return ids.astype(np.int64), q, w


oldsim = pool.similarity_to_core
oldref = pool.core_reference
oldpoint = engine.point_variants
oldadd = pool.add_soft_prototypes


def install_pool_comparison(areas, cache):
    strong = torch.tensor([r.confidence == "strong" for r in areas], device="cuda")

    def capture(*args, **kw):
        res = oldpoint(*args, **kw)
        cache["start"] = res[1].clone()
        return res

    def ref(ctx, proj, raw, hits, core, chunk):
        sums, cnt = oldref(ctx, proj, raw, hits, core, chunk)
        if "vec" not in cache:
            vec = sums.new_zeros((2, len(areas), 768))
            for i in range(0, len(core), chunk):
                sl = slice(i, i + chunk)
                if not core[sl].any():
                    continue
                l, c, f, h = teacher_terms(
                    ctx, proj, raw, hits, i, min(i + chunk, len(core))
                )
                v = core[sl] & (h & (l.norm(dim=1) > 0)).cpu().numpy()
                for dst, src in zip(vec, [l, c + f]):
                    dst.index_add_(
                        0,
                        torch.as_tensor(
                            ctx["aa"][sl][v], device="cuda", dtype=torch.long
                        ),
                        normalize(src[v], dim=1),
                    )
            cache.update(
                vec=vec, cnt=cnt.clone(), guide=assign(*vec), original=normalize(sums)
            )
        else:
            assert torch.equal(cnt, cache["cnt"])
        cache["alt"] = torch.zeros_like(sums)
        cache["changes"] = 0
        return sums, cnt

    def sim(l, c, f, h, sums, cnt, core, dst):
        delta, ok, lu = oldsim(l, c, f, h, sums, cnt, core, dst)
        ou = normalize(c + f)
        own = torch.as_tensor(core, device="cuda") & ok
        a, b = cache["vec"][:, dst]
        a[own] -= lu[own]
        b[own] -= ou[own]
        d = ((ou - lu) * assign(a, b)).sum(1)
        new = torch.where(strong[dst] & ok, d, delta)
        cache["changes"] += int((((new > 0.03) != (delta > 0.03)) & ok).sum())
        cache["delta"] = new
        return delta, ok, lu

    def add(
        sums, tuning, dst, ls, od, calibrated, delta, eligible, activity, region_gain
    ):
        oldadd(
            sums,
            tuning,
            dst,
            ls,
            od,
            calibrated,
            delta,
            eligible,
            activity,
            region_gain,
        )
        use = eligible & (cache["delta"] > 0.03)
        cache["alt"].index_add_(
            0,
            dst,
            torch.where(use[:, None], normalize(ls + 2 * od), normalize(calibrated)),
        )

    pool.core_reference = ref
    pool.similarity_to_core = sim
    pool.add_soft_prototypes = add
    engine.point_variants = capture


def expand(idx, areas, cache, joint):
    rows = []
    pts = []
    groups = []
    for i, r in enumerate(areas):
        if r.confidence != "strong":
            continue
        core = np.zeros(len(idx.xyz), bool)
        core[r.core] = True
        pos, neg = evidence_for_points(
            idx.frames, idx.entries, idx.point_masks, idx.cameras, r.pool, core
        )
        near = core.copy()
        near[idx.graph[r.points].indices] = True
        ix = np.flatnonzero(near & (pos > 0) & ~core & ((pos == 1) | (neg > 0)))
        if not len(ix):
            continue
        rows.append((i, ix, pos[ix], neg[ix]))
        pts.append(ix)
        groups.append(np.full(len(ix), i))
    if not pts:
        return areas, 0, 0
    p = np.concatenate(pts)
    grp = np.concatenate(groups)
    vals = []
    for j in range(0, len(p), 4096):
        sl = slice(j, j + 4096)
        ix = p[sl]
        a, b = cache["raw"][ix].split((768, 256), 1)
        l, c, f = joint.terms(
            cache["pixel"][ix],
            normalize(a),
            normalize(b),
            torch.as_tensor(cache["hits"][ix] > 0, device="cuda"),
        )
        guide = cache["guide"][grp[sl]]
        vals.append(
            torch.stack([(normalize(x) * guide).sum(1) for x in [l, c + f]], 1)
            .cpu()
            .numpy()
        )
    scores = np.concatenate(vals)
    off = 0
    result = list(areas)
    plus = minus = 0
    for i, ix, pos, neg in rows:
        r = areas[i]
        best = scores[off : off + len(ix)].max(1)
        off += len(ix)
        # Admit supported single-view points only through a connected path to A.
        grow = ix[(pos == 1) & (neg == 0) & (best >= 0.5)]
        veto = ix[(neg >= pos) & (best < 0.15)]
        mask = np.zeros(len(idx.xyz), bool)
        mask[r.points] = True
        mask[veto] = False
        seed = mask.copy()
        mask[grow] = True
        kept = np.flatnonzero(component_mask(mask, idx.graph, seed))
        assert np.isin(r.core, kept).all()
        plus += len(np.setdiff1d(kept, r.points))
        minus += len(np.setdiff1d(r.points, kept))
        result[i] = replace(r, points=kept)
    print("added/removed", plus, minus)
    return result, plus, minus


@torch.inference_mode()
def run(args, bank_file):
    key = args.scene
    joint = JointCalibration.from_file(args.projection)
    banks = (
        joint.queries
        if args.mp_queries is None
        else {
            "21": torch.as_tensor(
                np.load(args.mp_queries)["query"], device="cuda"
            ).float()
        }
    )
    work = args.cache
    evidence = work / "evidence" / key
    meta = json.loads((evidence / "capture.json").read_text())
    frames = load_frames(evidence, meta)
    xyz = np.load(evidence / "mesh.npz")["xyz"]
    seen = np.zeros(len(xyz), bool)
    for f in frames:
        seen[f.ids] = True
    idx = SceneAnchors(
        evidence,
        xyz,
        frames,
        indexed=True,
        indexed_proposals=True,
        bank_device="cpu",
        prefetch_io=True,
        bank_file=bank_file,
    )
    areas, _ = idx.schedule(first_only=False)
    path = args.output
    cache = {}
    out = {
        "nstrong": sum(r.confidence == "strong" for r in areas),
        "nareas": len(areas),
        "seen": seen,
    }

    def direct(ctx, source):
        cache["direct"] = source[2]
        if "rec" not in cache:
            cache.update(pixel=ctx["pixel"], raw=source[0], hits=source[1])
            ids, v, s, axes, _ = capture_direct(
                ctx, source, joint, np.load(args.projection)
            )

            use = (source[1][ids] >= 3) & (s > 0.55)
            cache["rec"] = (ids[use], v[use], axes)

    def evaluate(name, x):
        for suffix, field in [("", x), ("R", apply_protected(x.clone(), cache["rec"]))]:
            for n, q in banks.items():
                out[name + suffix + "_" + n] = (
                    torch.cat([(z @ q.T).argmax(1) for z in field.split(4096)])
                    .cpu()
                    .numpy()
                    .astype(np.int16)
                )

    def pair(areas, name, alt):
        install_pool_comparison(areas, cache)
        pack = engine.load_selected_semantics(
            key,
            work,
            joint,
            return_evidence=True,
            geometry_root=args.geometry,
            chunk=4096,
            compact=True,
            scheduled=(idx, meta, seen, areas),
            source_probe=direct,
        )
        _, _, ctx, field, proto, owner, reliable, normals, edges, _, archive, choice = (
            pack
        )
        surface = local_surface_graph(
            xyz, normalize(torch.as_tensor(normals), dim=1).numpy(), edges, owner
        )
        apply_A_decay(
            field, proto, xyz, surface, ctx["visible"], ctx["all_a"], owner, reliable
        )
        evaluate(name, field)
        if args.save_features:
            np.save(path.with_suffix("." + name + ".npy"), field.cpu().numpy())
        out[alt + "_changes"] = cache["changes"]
        out[name + "_members"] = len(ctx["ids"])
        out[name + "_covered"] = int(ctx["all_a"].sum())
        print(key, name, len(ctx["ids"]), cache["changes"], flush=True)
        pr = (
            cache["alt"]
            / torch.as_tensor(
                np.bincount(ctx["aa"], minlength=len(areas)), device="cuda"
            )[:, None]
        )
        assert torch.isfinite(pr).all()
        count = np.bincount(ctx["ids"], minlength=len(xyz))
        part = np.flatnonzero(count[ctx["ids"]] == 1)
        out[name + "_multiplicity"] = count.astype(np.int32)
        sel = engine.choose_consensus(
            ctx["ids"],
            ctx["verts"],
            normalize(pr, dim=1),
            ctx["camera_seen"],
            ctx["kind"],
            ctx["agreement"],
            None,
            feature_rows=ctx["aa"],
            batch=2048,
        )
        final = cache["start"].clone()
        for off in range(0, len(part), 2048):
            ids = part[off : off + 2048]
            final[ctx["ids"][ids]] = pr[ctx["aa"][ids]]
        ov, vectors = engine.overlap_vectors(
            ctx, pr, sel, cache["direct"], count > 1, False, 2048
        )
        final[ov] = vectors
        _, ow, rel = engine.apply_gray_completion(ctx, normals, final, archive)
        apply_A_decay(final, pr, xyz, surface, ctx["visible"], ctx["all_a"], ow, rel)
        evaluate(alt, final)
        if args.save_features:
            np.save(path.with_suffix("." + alt + ".npy"), final.cpu().numpy())
        for k in ["start", "alt", "direct"]:
            del cache[k]

    pair(areas, "B", "C")
    areas, out["plus"], out["minus"] = expand(idx, areas, cache, joint)
    for k in ["pixel", "raw"]:
        del cache[k]
    pair(areas, "D", "E")
    with path.with_suffix(".partial").open("wb") as f:
        np.savez(f, **out)
    path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    for flag in ["cache", "geometry", "projection", "output", "mp-queries"]:
        parser.add_argument("--" + flag, type=Path, required=flag != "mp-queries")
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="Write the four pre-recovery semantic fields",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix != ".npz":
        parser.error("Output must be .npz")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    sw.region_observations = indexed_obs
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            run(args, Path(tmp) / "bank.f16")
    finally:
        sw.region_observations = obs
        pool.similarity_to_core = oldsim
        pool.add_soft_prototypes = oldadd
        pool.core_reference = oldref
        engine.point_variants = oldpoint
