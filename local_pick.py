"""local hypothesis picking: per slic region, pick the closest of a few rendered candidates (oracle = upper bound)."""
import argparse
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import color
from skimage.segmentation import slic

from condcolor.protocol import evaluate_dir, load_truth, split_ids


def ab_of(folder, iid, hw):
    im = Image.open(f"outputs/{folder}/{iid}.png").convert("RGB")
    if im.size != (hw[1], hw[0]):
        im = im.resize((hw[1], hw[0]), Image.BICUBIC)
    return color.rgb2lab(np.asarray(im, dtype=np.float32) / 255)[..., 1:]


def regions(L, n, side=400):
    if n == 1:
        return np.zeros(L.shape, int)
    h, w = L.shape
    s = side / max(h, w)
    small = np.asarray(Image.fromarray(L.astype(np.float32)).resize((max(1, round(w * s)), max(1, round(h * s)))))
    lab = slic(small / 100, n_segments=n, compactness=0.1, channel_axis=None, start_label=0)
    return np.asarray(Image.fromarray(lab.astype(np.int32)).resize((w, h), Image.NEAREST))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", default=["fuse_base", "fuse_tonal_l050", "fuse_tonal_l100"])
    ap.add_argument("--segs", nargs="+", type=int, default=[1, 4, 16, 64])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()

    ids = split_ids(a.split)
    for f in a.cands:
        miss = [i for i in ids if not Path(f"outputs/{f}/{i}.png").exists()]
        if miss:
            raise SystemExit(f"outputs/{f} is missing {len(miss)} {a.split} images")
    dirs = {n: Path(f"outputs/pick_s{n}") for n in a.segs}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    share = {n: np.zeros(len(a.cands)) for n in a.segs}

    for k, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        lab_t = color.rgb2lab(truth)
        cs = np.stack([ab_of(f, iid, truth.shape[:2]) for f in a.cands])
        err = np.sqrt(((cs - lab_t[None, ..., 1:]) ** 2).sum(-1))
        for n, d in dirs.items():
            seg = regions(lab_t[..., 0], n)
            nseg = seg.max() + 1
            tot = np.stack([np.bincount(seg.ravel(), e.ravel(), nseg) for e in err])
            choice = tot.argmin(0)[seg]
            ab = np.take_along_axis(cs, choice[None, ..., None].repeat(2, -1), 0)[0]
            share[n] += np.bincount(choice.ravel(), minlength=len(a.cands)) / choice.size / len(ids)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rgb = np.clip(color.lab2rgb(np.concatenate([lab_t[..., :1], ab], 2)), 0, 1)
            Image.fromarray((rgb * 255).round().astype(np.uint8)).save(d / f"{iid}.png")
        if k % 10 == 0:
            print(f"{k}/{len(ids)}")

    res = {n: evaluate_dir(d, a.split) for n, d in dirs.items()}
    print(f"\n{a.split} dE_ab, oracle pick per region among {', '.join(a.cands)}:")
    for n in a.segs:
        print(f"{n} regions: {res[n]['delta_e_ab']:.2f} ({100 * res[n]['sat']:.0f}%), picked "
              + " / ".join(f"{100 * s:.0f}%" for s in share[n]))


if __name__ == "__main__":
    main()
