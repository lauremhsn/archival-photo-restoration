"""explicit local correction, no training: a (simulated) user gives one grey slic region its colour,
we shift that region's existing ab by (given - current mean), feathered inward only. repeat."""
import argparse
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage import color

from condcolor.protocol import evaluate_dir, load_truth, split_ids
from fusion import ab_of
from local_pick import regions


def palette(k=64):
    p = Path("cache/regedit_palette64.npy")
    if p.exists():
        return np.load(p)
    from bits import kmeans
    px = []
    for i in split_ids("train")[::6]:
        im = Image.open(f"data/matson/images/{i}.jpg").convert("RGB")
        im.thumbnail((96, 96))
        px.append(color.rgb2lab(np.asarray(im, dtype=np.float32) / 255)[..., 1:].reshape(-1, 2))
    px = np.concatenate(px)
    px = px[np.random.default_rng(0).choice(len(px), min(30000, len(px)), replace=False)]
    pal = kmeans(px.astype(np.float64), k)
    p.parent.mkdir(exist_ok=True)
    np.save(p, pal)
    print("palette done")
    return pal


def inward(mask, r):
    return np.clip(distance_transform_edt(mask) / max(r, 1e-6), 0, 1).astype(np.float32)


def choose(cur, truth_ab, seg, nseg, want, policy, done):
    """worst = most total error now, gain = biggest drop in total error if fixed (hard mask)"""
    err = np.sqrt(((cur - truth_ab) ** 2).sum(-1))
    flat = seg.ravel()
    if policy == "worst":
        score = np.bincount(flat, err.ravel(), nseg)
    else:
        size = np.maximum(np.bincount(flat, minlength=nseg), 1)
        cmean = np.stack([np.bincount(flat, cur[..., c].ravel(), nseg) for c in (0, 1)], 1) / size[:, None]
        new = np.sqrt(((cur + (want - cmean)[seg] - truth_ab) ** 2).sum(-1))
        score = np.bincount(flat, (err - new).ravel(), nseg)
    score[done] = -np.inf
    return int(score.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", nargs="+", default=["fuse_base", "fusenet_res"])
    ap.add_argument("--segs", nargs="+", type=int, default=[64, 128])
    ap.add_argument("--counts", nargs="+", type=int, default=[1, 2, 5, 10])
    ap.add_argument("--feather", type=float, default=0.006, help="inward feather as a share of the long side")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--side", type=int, default=1024, help="work at this long side, the scorer resizes back")
    a = ap.parse_args()
    ids = split_ids(a.split)
    pal = palette()
    runs = [(p, q) for p, q in (("worst", False), ("gain", False), ("gain", True))]
    name = lambda base, s, p, q, c: f"regedit_{base}_s{s}_{p}{'_q' if q else ''}_n{c}"
    for base in a.bases:
        for s in a.segs:
            for p, q in runs:
                for c in a.counts:
                    Path(f"outputs/{name(base, s, p, q, c)}").mkdir(parents=True, exist_ok=True)
    for base in a.bases:
        Path(f"outputs/regedit_{base}_n0").mkdir(parents=True, exist_ok=True)
    drift = {}

    for k, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        if max(truth.shape[:2]) > a.side:
            im = Image.fromarray((truth * 255).round().astype(np.uint8))
            im.thumbnail((a.side, a.side), Image.LANCZOS)
            truth = np.asarray(im, dtype=np.float32) / 255
        lab = color.rgb2lab(truth)
        for base in a.bases:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rgb = np.clip(color.lab2rgb(np.concatenate([lab[..., :1], ab_of(base, iid, truth.shape[:2])], 2)), 0, 1)
            Image.fromarray((rgb * 255).round().astype(np.uint8)).save(f"outputs/regedit_{base}_n0/{iid}.png")
        r = a.feather * max(truth.shape[:2])
        for s in a.segs:
            seg = regions(lab[..., 0], s)
            nseg = seg.max() + 1
            size = np.maximum(np.bincount(seg.ravel(), minlength=nseg), 1)
            tmean = np.stack([np.bincount(seg.ravel(), lab[..., c].ravel(), nseg) for c in (1, 2)], 1) / size[:, None]
            qmean = pal[((tmean[:, None] - pal[None]) ** 2).sum(-1).argmin(1)]
            for base in a.bases:
                b0 = ab_of(base, iid, truth.shape[:2])
                for p, q in runs:
                    want = qmean if q else tmean
                    cur, done = b0.copy(), []
                    for t in range(1, max(a.counts) + 1):
                        j = choose(cur, lab[..., 1:], seg, nseg, want, p, done)
                        done.append(j)
                        m = seg == j
                        ys, xs = np.nonzero(m)
                        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                        w = inward(np.pad(m[y0:y1, x0:x1], 1), r)[1:-1, 1:-1]
                        cur[y0:y1, x0:x1] += w[..., None] * (want[j] - cur[m].mean(0))
                        if t in a.counts:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                rgb = np.clip(color.lab2rgb(np.concatenate([lab[..., :1], cur], 2)), 0, 1)
                            Image.fromarray((rgb * 255).round().astype(np.uint8)).save(f"outputs/{name(base, s, p, q, t)}/{iid}.png")
                    key = (base, s, p, q)
                    drift[key] = drift.get(key, 0) + np.linalg.norm(cur.mean((0, 1)) - b0.mean((0, 1))) / len(ids)
        if k % 10 == 0:
            print(f"{k}/{len(ids)}")

    print(f"\n{a.split} dE_ab after n region fixes (exact colour unless q; q = 64-colour palette, log2(regions)+6 bits per fix):")
    for base in a.bases:
        print(f"{base} unedited at this size: {evaluate_dir(Path(f'outputs/regedit_{base}_n0'), a.split)['delta_e_ab']:.2f}")
        for s in a.segs:
            for p, q in runs:
                res = [evaluate_dir(Path(f"outputs/{name(base, s, p, q, c)}"), a.split)["delta_e_ab"] for c in a.counts]
                print(f"{base} {s} regions {p}{' q' if q else ''}: " + " ".join(f"{c} fix {v:.2f}" for c, v in zip(a.counts, res))
                      + f" | global drift after {max(a.counts)} {drift[(base, s, p, q)]:.2f}")


if __name__ == "__main__":
    main()
