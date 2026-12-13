"""region fixes v2: guided-filter blending, neighbour propagation, system-picked regions. palette colours only.
blends are compared on the exact same fixes (the inward run's choices)."""
import argparse
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from skimage import color

from condcolor.protocol import evaluate_dir, load_truth, split_ids
from fusion import ab_of
from local_pick import regions
from region_edit import choose, inward, palette

SL, SAB, FRAC = 6.0, 8.0, 0.5  # neighbour similarity scales and max share


def guided(I, p, r, eps):
    """he et al. guided filter, I and p 2d float"""
    box = lambda x: uniform_filter(x, size=2 * r + 1, mode="reflect")
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    b = mp - a * mI
    return box(a) * I + box(b)


def neighbours(seg, nseg):
    pairs = set()
    for u, v in ((seg[:, :-1], seg[:, 1:]), (seg[:-1, :], seg[1:, :])):
        d = u != v
        pairs.update(zip(u[d].tolist(), v[d].tolist()))
    nb = [set() for _ in range(nseg)]
    for i, j in pairs:
        nb[i].add(j)
        nb[j].add(i)
    return nb


def disagreement(seg, nseg, size, abs_):
    """per region spread of the models' local colour (each model's global cast removed), times sqrt(area)"""
    r = np.stack([x - x.mean((0, 1)) for x in abs_])
    v = r.var(0).sum(-1)
    return np.sqrt(size) * np.bincount(seg.ravel(), v.ravel(), nseg) / size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="fusenet_res")
    ap.add_argument("--models", nargs="+", default=["fusenet_res", "fuse_base", "ddcolor_paper", "sprc_cls_resnet18_k64_rb0.5_median"],
                    help="for the disagreement policy")
    ap.add_argument("--segs", type=int, default=64)
    ap.add_argument("--counts", nargs="+", type=int, default=[1, 2, 5, 10])
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--feather", type=float, default=0.006)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    ids = split_ids(a.split)
    pal = palette()
    # name: (guided (r, eps) or None, propagate, policy)
    cfgs = {"inward": (None, False, "gain"), "g12": ((12, 4e-4), False, "replay"), "g24": ((24, 2.5e-3), False, "replay"),
            "g48": ((48, 2.5e-3), False, "replay"), "g24p": ((24, 2.5e-3), True, "replay"),
            "g24_dis": ((24, 2.5e-3), False, "disagree"), "g24p_dis": ((24, 2.5e-3), True, "disagree")}
    out = lambda c, n: Path(f"outputs/regedit2_{a.base}_{c}_n{n}")
    for c in cfgs:
        for n in a.counts:
            out(c, n).mkdir(parents=True, exist_ok=True)
    stats = {c: np.zeros(3) for c in cfgs}  # drift, outside change, adherence
    maxseg = 0

    for k, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        if max(truth.shape[:2]) > a.side:
            im = Image.fromarray((truth * 255).round().astype(np.uint8))
            im.thumbnail((a.side, a.side), Image.LANCZOS)
            truth = np.asarray(im, dtype=np.float32) / 255
        lab = color.rgb2lab(truth)
        L, gt = lab[..., 0], lab[..., 1:]
        I = (L / 100).astype(np.float64)
        b0 = ab_of(a.base, iid, truth.shape[:2]).astype(np.float64)
        seg = regions(L, a.segs)
        nseg = seg.max() + 1
        maxseg = max(maxseg, nseg)
        size = np.maximum(np.bincount(seg.ravel(), minlength=nseg), 1)
        rmean = lambda x: np.stack([np.bincount(seg.ravel(), x[..., c].ravel(), nseg) for c in (0, 1)], 1) / size[:, None]
        tmean = rmean(gt)
        want = pal[((tmean[:, None] - pal[None]) ** 2).sum(-1).argmin(1)]
        mL = np.bincount(seg.ravel(), L.ravel(), nseg) / size
        mab = rmean(b0)
        nb = neighbours(seg, nseg)
        dis_order = np.argsort(-disagreement(seg, nseg, size, [ab_of(m, iid, truth.shape[:2]) for m in a.models]))
        seq = []
        for c, (gf, prop, pol) in cfgs.items():
            cur, F, done, touched = b0.copy(), np.zeros_like(b0), [], np.zeros(nseg, bool)
            for t in range(1, max(a.counts) + 1):
                if pol == "gain":
                    j = choose(cur, gt, seg, nseg, want, "gain", done)
                    seq.append(j)
                elif pol == "replay":
                    j = seq[t - 1]
                else:
                    j = int(next(r for r in dis_order if r not in done))
                done.append(j)
                m = seg == j
                d = want[j] - cur[m].mean(0)
                if gf is None:
                    ys, xs = np.nonzero(m)
                    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                    w = inward(np.pad(m[y0:y1, x0:x1], 1), a.feather * max(L.shape))[1:-1, 1:-1]
                    cur[y0:y1, x0:x1] += w[..., None] * d
                else:
                    F[m] += d
                    touched[j] = True
                    if prop:
                        for i in nb[j]:
                            if i in done:
                                continue
                            s = FRAC * np.exp(-(mL[i] - mL[j]) ** 2 / (2 * SL ** 2) - ((mab[i] - mab[j]) ** 2).sum() / (2 * SAB ** 2))
                            if s > 0.05:
                                F[seg == i] += s * d
                                touched[i] = True
                    cur = b0 + np.stack([guided(I, F[..., ch], gf[0], gf[1]) for ch in (0, 1)], -1)
                if t in a.counts:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rgb = np.clip(color.lab2rgb(np.concatenate([L[..., None], cur], 2)), 0, 1)
                    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out(c, t) / f"{iid}.png")
            fixed = np.isin(seg, done)
            outside = ~(fixed | touched[seg]) if gf is not None else ~fixed
            stats[c] += np.array([np.linalg.norm(cur.mean((0, 1)) - b0.mean((0, 1))),
                                  np.sqrt(((cur - b0)[outside] ** 2).sum(-1)).mean() if outside.any() else 0.0,
                                  np.mean([np.linalg.norm(cur[seg == j].mean(0) - want[j]) for j in done])]) / len(ids)
        if k % 10 == 0:
            print(f"{k}/{len(ids)}")

    print(f"\n{a.split} dE_ab, base {a.base}, palette colours, max {maxseg} slic regions per photo "
          f"({int(np.ceil(np.log2(maxseg)))} + 6 bits per fix, 6 if the system picks the region):")
    ref = Path(f"outputs/regedit_{a.base}_n0")
    if all((ref / f"{i}.png").exists() for i in ids):
        print(f"unedited {a.base} at this size: {evaluate_dir(ref, a.split)['delta_e_ab']:.2f}")
    else:
        print(f"unedited {a.base}: {evaluate_dir(Path(f'outputs/{a.base}'), a.split)['delta_e_ab']:.2f} (full size)")
    for c in cfgs:
        res = [evaluate_dir(out(c, n), a.split) for n in a.counts]
        print(f"{c}: " + " ".join(f"{n} fix {r['delta_e_ab']:.2f}" for n, r in zip(a.counts, res))
              + f" | colourfulness {100 * res[-1]['sat']:.0f}%, after {max(a.counts)}: drift {stats[c][0]:.2f},"
              f" change outside fixes {stats[c][1]:.2f}, off target {stats[c][2]:.2f}")


if __name__ == "__main__":
    main()
