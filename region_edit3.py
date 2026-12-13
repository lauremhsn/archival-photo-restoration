"""region fixes v3: partial replacement (gamma) and safe two-hop propagation, on the same fixes as before."""
import argparse
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import color

from condcolor.protocol import evaluate_dir, load_truth, split_ids
from fusion import ab_of
from local_pick import regions
from region_edit import choose, inward, palette
from region_edit2 import SAB, SL, FRAC, guided, neighbours

GF = (24, 2.5e-3)
EDGE = 10.0  # mean |dL| across a shared boundary above this blocks spreading


def sim(i, j, mL, mab):
    return np.exp(-(mL[i] - mL[j]) ** 2 / (2 * SL ** 2) - ((mab[i] - mab[j]) ** 2).sum() / (2 * SAB ** 2))


def edge_strength(seg, L, nseg):
    """mean |dL| over each shared boundary, keyed by min*nseg+max"""
    keys, diffs = [], []
    for (u, v), (lu, lv) in (((seg[:, :-1], seg[:, 1:]), (L[:, :-1], L[:, 1:])), ((seg[:-1, :], seg[1:, :]), (L[:-1, :], L[1:, :]))):
        d = u != v
        a, b = u[d], v[d]
        keys.append(np.minimum(a, b) * nseg + np.maximum(a, b))
        diffs.append(np.abs(lu[d] - lv[d]))
    keys, diffs = np.concatenate(keys), np.concatenate(diffs)
    s = np.bincount(keys, diffs, nseg * nseg)
    n = np.bincount(keys, minlength=nseg * nseg)
    return s / np.maximum(n, 1)


def spread(j, hops, done, nb, mL, mab, es, nseg):
    """weights for regions reached from seed j: one hop as before, or two hops with path products, seed check, edge check, max path"""
    out = {}
    if hops == 1:
        for i in nb[j]:
            if i not in done:
                s = FRAC * sim(i, j, mL, mab)
                if s > 0.05:
                    out[i] = s
        return out
    front = {j: 1.0}
    for _ in range(hops):
        nxt = {}
        for u, wu in front.items():
            for i in nb[u]:
                if i in done or i == j:
                    continue
                if es[min(u, i) * nseg + max(u, i)] > EDGE or sim(i, j, mL, mab) < 0.1:
                    continue
                w = wu * FRAC * sim(i, u, mL, mab)
                if w > 0.05 and w > max(out.get(i, 0), nxt.get(i, 0)):
                    nxt[i] = w
        for i, w in nxt.items():
            out[i] = max(out.get(i, 0), w)
        front = nxt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="fusenet_res")
    ap.add_argument("--segs", type=int, default=64)
    ap.add_argument("--counts", nargs="+", type=int, default=[1, 2, 5, 10])
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    ids = split_ids(a.split)
    pal = palette()
    cfgs = {"g24p": (1, 1.0), "g24p_gam075": (1, 0.75), "g24p_gam05": (1, 0.5), "g24p_gam0": (1, 0.0), "g24p2": (2, 1.0)}  # hops, gamma
    out = lambda c, n: Path(f"outputs/regedit3_{a.base}_{c}_n{n}")
    for c in cfgs:
        for n in a.counts:
            out(c, n).mkdir(parents=True, exist_ok=True)
    reach = {c: 0.0 for c in cfgs}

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
        size = np.maximum(np.bincount(seg.ravel(), minlength=nseg), 1)
        rmean = lambda x: np.stack([np.bincount(seg.ravel(), x[..., c].ravel(), nseg) for c in (0, 1)], 1) / size[:, None]
        want = pal[((rmean(gt)[:, None] - pal[None]) ** 2).sum(-1).argmin(1)]
        mL, mab = np.bincount(seg.ravel(), L.ravel(), nseg) / size, rmean(b0)
        nb, es = neighbours(seg, nseg), edge_strength(seg, L, nseg)

        # same fix sequence as regedit2: inward blend, largest gain
        cur, seq = b0.copy(), []
        for t in range(max(a.counts)):
            j = choose(cur, gt, seg, nseg, want, "gain", seq)
            seq.append(j)
            m = seg == j
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            w = inward(np.pad(m[y0:y1, x0:x1], 1), 0.006 * max(L.shape))[1:-1, 1:-1]
            cur[y0:y1, x0:x1] += w[..., None] * (want[j] - cur[m].mean(0))

        for c, (hops, gam) in cfgs.items():
            cur, F, done, touched = b0.copy(), np.zeros_like(b0), [], np.zeros(nseg, bool)
            for t, j in enumerate(seq, 1):
                done.append(j)
                m = seg == j
                mu = cur[m].mean(0)
                F[m] += (want[j] - mu) + (gam - 1) * (cur[m] - mu)
                for i, s in spread(j, hops, done, nb, mL, mab, es, nseg).items():
                    F[seg == i] += s * (want[j] - mu)
                    touched[i] = True
                cur = b0 + np.stack([guided(I, F[..., ch], *GF) for ch in (0, 1)], -1)
                if t in a.counts:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rgb = np.clip(color.lab2rgb(np.concatenate([L[..., None], cur], 2)), 0, 1)
                    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out(c, t) / f"{iid}.png")
            reach[c] += touched.sum() / len(ids)
        if k % 10 == 0:
            print(f"{k}/{len(ids)}")

    print(f"\n{a.split} dE_ab, base {a.base}, same fixes as regedit2 (palette colours, guided r24):")
    for c, (hops, gam) in cfgs.items():
        res = [evaluate_dir(out(c, n), a.split) for n in a.counts]
        print(f"{c} (hops {hops}, gamma {gam:g}): " + " ".join(f"{n} fix {r['delta_e_ab']:.2f}" for n, r in zip(a.counts, res))
              + f" | colourfulness {100 * res[-1]['sat']:.0f}%, regions reached by spreading {reach[c]:.1f}")


if __name__ == "__main__":
    main()
