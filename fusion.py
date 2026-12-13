"""global-local fusion: our global/tonal colour + another model's local colour. no training."""
import argparse
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import color

from condcolor.protocol import evaluate_dir, load_truth, split_ids


def ab_of(folder, iid, hw):
    im = Image.open(f"outputs/{folder}/{iid}.png").convert("RGB")
    if im.size != (hw[1], hw[0]):
        im = im.resize((hw[1], hw[0]), Image.BICUBIC)
    return color.rgb2lab(np.asarray(im, dtype=np.float32) / 255)[..., 1:]


def tonal(ab, L):
    """per-image fit ab = c0 + c1 * L, returns the fitted field"""
    X = np.stack([np.ones(L.size), L.ravel() / 100], 1)
    coef, *_ = np.linalg.lstsq(X, ab.reshape(-1, 2), rcond=None)
    return (X @ coef).reshape(ab.shape)


def fuse(how, lam, co, cd, L):
    if how == "add":
        return co + lam * (cd - cd.mean((0, 1)))
    if how == "interp":
        mo = co.mean((0, 1))
        return mo + (1 - lam) * (co - mo) + lam * (cd - cd.mean((0, 1)))
    fo, fd = tonal(co, L), tonal(cd, L)
    return fo + (1 - lam) * (co - fo) + lam * (cd - fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sig17ft_cast_best64")
    ap.add_argument("--donor", default="ddcolor_paper")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--lams", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--methods", nargs="+", default=["add", "interp", "tonal"])
    a = ap.parse_args()

    ids = split_ids(a.split)
    for f in (a.base, a.donor):
        miss = [i for i in ids if not Path(f"outputs/{f}/{i}.png").exists()]
        if miss:
            raise SystemExit(f"outputs/{f} is missing {len(miss)} {a.split} images")
    runs = [("base", 0.0)] + [(m, l) for m in a.methods for l in a.lams]
    dirs = {r: Path(f"outputs/fuse_{r[0]}" + ("" if r[0] == "base" else f"_l{round(r[1] * 100):03d}")) for r in runs}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    for n, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        L = color.rgb2lab(truth)[..., :1]
        co, cd = ab_of(a.base, iid, truth.shape[:2]), ab_of(a.donor, iid, truth.shape[:2])
        for r, d in dirs.items():
            ab = co if r[0] == "base" else fuse(r[0], r[1], co, cd, L[..., 0])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rgb = np.clip(color.lab2rgb(np.concatenate([L, ab], 2)), 0, 1)
            Image.fromarray((rgb * 255).round().astype(np.uint8)).save(d / f"{iid}.png")
        if n % 10 == 0:
            print(f"{n}/{len(ids)}")

    res = {r: evaluate_dir(d, a.split) for r, d in dirs.items()}
    print(f"\n{a.split} dE_ab, base {a.base}, donor {a.donor} (base alone {res[('base', 0.0)]['delta_e_ab']:.2f}):")
    for m in a.methods:
        print(f"{m}: " + " ".join(f"l{l:g} {res[(m, l)]['delta_e_ab']:.2f} ({100 * res[(m, l)]['sat']:.0f}%)" for l in a.lams))


if __name__ == "__main__":
    main()
