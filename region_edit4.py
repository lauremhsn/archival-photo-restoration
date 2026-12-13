"""region fixes on SAM regions (grey only) vs slic. same palette colours, same gain picks, same blends."""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage import color
from skimage.measure import label

from condcolor.protocol import evaluate_dir, load_truth, split_ids
from fusion import ab_of
from local_pick import regions
from region_edit import choose, inward, palette
from region_edit2 import guided, neighbours
from region_edit3 import spread

GF = (24, 2.5e-3)


def sam_gen(ckpt, model):
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model]()
    sam.load_state_dict(torch.load(ckpt, map_location="cpu"))
    sam.to(dev).eval()
    print(f"sam {model} on {dev}")
    return SamAutomaticMaskGenerator(sam, points_per_side=32, pred_iou_thresh=0.86, stability_score_thresh=0.92)


def partition(masks, hw, min_frac, cap):
    """overlapping sam masks -> one label per pixel. small on top, leftovers and crumbs go to the nearest region"""
    lab0 = np.zeros(hw, np.int32)
    for k, m in enumerate(sorted(masks, key=lambda m: -m["area"]), 1):
        lab0[m["segmentation"]] = k
    seg = label(lab0, background=-1, connectivity=1)  # connected pieces, leftover blobs included
    ids, cnt = np.unique(seg, return_counts=True)
    keep = ids[np.argsort(-cnt)][:cap]
    keep = keep[cnt[np.searchsorted(ids, keep)] >= min_frac * seg.size]
    good = np.isin(seg, keep)
    if not good.any():
        return np.zeros(hw, int)
    _, idx = distance_transform_edt(~good, return_indices=True)
    seg = np.where(good, seg, seg[tuple(idx)])
    return np.unique(seg, return_inverse=True)[1].reshape(hw)


def hybrid(sam, L, big=0.08, n=64, min_frac=0.001):
    """sam objects kept whole, big sam blobs (hillside, leftovers) cut up by slic"""
    sl = regions(L, n)
    size = np.bincount(sam.ravel())
    cut = size[sam] > big * sam.size
    seg = np.where(cut, (sam + 1) * (sl.max() + 1) + sl, sam)
    seg = label(seg, background=-1, connectivity=1)
    ids, cnt = np.unique(seg, return_counts=True)
    good = np.isin(seg, ids[cnt >= min_frac * seg.size])
    _, idx = distance_transform_edt(~good, return_indices=True)
    seg = np.where(good, seg, seg[tuple(idx)])
    return np.unique(seg, return_inverse=True)[1].reshape(seg.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="fusenet_res")
    ap.add_argument("--counts", nargs="+", type=int, default=[1, 2, 5, 10])
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ckpt", default="checkpoints/sam_vit_b_01ec64.pth")
    ap.add_argument("--model", default="vit_b")
    ap.add_argument("--min-frac", type=float, default=0.001)
    ap.add_argument("--cap", type=int, default=128)
    a = ap.parse_args()
    ids = split_ids(a.split)
    pal = palette()
    segs = ["slic64", "sam", "slicm", "hyb"]  # slicm = slic with as many regions as sam, hyb = sam objects + slic on big blobs
    cfgs = ["inward", "g24p"]
    out = lambda s, c, n: Path(f"outputs/regedit4_{a.base}_{s}_{c}_n{n}")
    for s in segs:
        for c in cfgs:
            for n in a.counts:
                out(s, c, n).mkdir(parents=True, exist_ok=True)
    cache = Path("cache/sam")
    cache.mkdir(parents=True, exist_ok=True)
    gen = None
    ceil = {s: np.zeros(3) for s in segs}  # regions, dE if every region gets its palette colour, its exact mean

    t0 = time.time()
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

        f = cache / f"{iid}_{a.side}.npy"
        if f.exists():
            sam = np.load(f)
        else:
            if gen is None:
                gen = sam_gen(a.ckpt, a.model)
            grey = np.repeat((np.clip(L / 100, 0, 1) * 255).round().astype(np.uint8)[..., None], 3, 2)  # grey only, no colour
            with torch.no_grad():
                sam = partition(gen.generate(grey), L.shape, a.min_frac, a.cap)
            np.save(f, sam.astype(np.int16))
        sam = sam.astype(int)
        maps = {"slic64": regions(L, 64), "sam": sam, "slicm": regions(L, int(sam.max()) + 1), "hyb": hybrid(sam, L)}

        for s, seg in maps.items():
            nseg = seg.max() + 1
            size = np.maximum(np.bincount(seg.ravel(), minlength=nseg), 1)
            rmean = lambda x: np.stack([np.bincount(seg.ravel(), x[..., c].ravel(), nseg) for c in (0, 1)], 1) / size[:, None]
            tmean = rmean(gt)
            want = pal[((tmean[:, None] - pal[None]) ** 2).sum(-1).argmin(1)]
            ceil[s] += np.array([nseg, np.sqrt(((want[seg] - gt) ** 2).sum(-1)).mean(),
                                 np.sqrt(((tmean[seg] - gt) ** 2).sum(-1)).mean()]) / len(ids)
            mL, mab = np.bincount(seg.ravel(), L.ravel(), nseg) / size, rmean(b0)
            nb = neighbours(seg, nseg)

            # inward with gain picks, then g24p replays those exact fixes
            cur, seq = b0.copy(), []
            for t in range(1, min(max(a.counts), nseg) + 1):
                j = choose(cur, gt, seg, nseg, want, "gain", seq)
                seq.append(j)
                m = seg == j
                ys, xs = np.nonzero(m)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                w = inward(np.pad(m[y0:y1, x0:x1], 1), 0.006 * max(L.shape))[1:-1, 1:-1]
                cur[y0:y1, x0:x1] += w[..., None] * (want[j] - cur[m].mean(0))
                if t in a.counts:
                    save(out(s, "inward", t), iid, L, cur)
            last = {"inward": cur}
            cur, F, done = b0.copy(), np.zeros_like(b0), []
            for t, j in enumerate(seq, 1):
                done.append(j)
                m = seg == j
                d = want[j] - cur[m].mean(0)
                F[m] += d
                for i, w in spread(j, 1, done, nb, mL, mab, None, nseg).items():
                    F[seg == i] += w * d
                cur = b0 + np.stack([guided(I, F[..., ch], *GF) for ch in (0, 1)], -1)
                if t in a.counts:
                    save(out(s, "g24p", t), iid, L, cur)
            last["g24p"] = cur
            for t in a.counts:  # fewer regions than fixes: keep the last state
                if t > len(seq):
                    for c in cfgs:
                        save(out(s, c, t), iid, L, last[c])
        print(f"{k}/{len(ids)} {time.time() - t0:.0f}s, sam regions {int(sam.max()) + 1}, hyb {int(maps['hyb'].max()) + 1}")

    print(f"\n{a.split} dE_ab, base {a.base}, palette colours, gain picks:")
    for s in segs:
        r, cp, ce = ceil[s]
        print(f"{s}: {r:.0f} regions avg (~{np.log2(r) + 6:.1f} bits per fix) | every region fixed: palette {cp:.2f}, exact {ce:.2f}")
        for c in cfgs:
            res = [evaluate_dir(out(s, c, n), a.split) for n in a.counts]
            print(f"  {c}: " + " ".join(f"{n} fix {x['delta_e_ab']:.2f}" for n, x in zip(a.counts, res))
                  + f" | colourfulness {100 * res[-1]['sat']:.0f}%")


def save(d, iid, L, ab):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb = np.clip(color.lab2rgb(np.concatenate([L[..., None], ab], 2)), 0, 1)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(d / f"{iid}.png")


if __name__ == "__main__":
    main()
