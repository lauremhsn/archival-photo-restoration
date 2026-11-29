"""quick probe for picking the control axis. it has stats + a fake-token pilot on condunet_none."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import warnings

from skimage.color import lab2rgb, rgb2lab

warnings.filterwarnings("ignore", message=".*negative Z values.*")

CHROMA_FLOOR = 5.0
GREEN_HUE = (100.0, 180.0)


def load_lab(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return rgb2lab(np.asarray(im, dtype=np.float64) / 255.0), im.size


def stats(lab):
    a, b = lab[..., 1], lab[..., 2]
    c = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360
    mask = c >= CHROMA_FLOOR
    green = mask & (h >= GREEN_HUE[0]) & (h < GREEN_HUE[1])
    return {"a": a.mean(), "b": b.mean(), "cov": mask.mean(), "green": green.mean()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--split", default="splits/colour_split.csv")
    p.add_argument("--pred", default="outputs/condunet_none")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    root = Path(args.root)
    img_dir = root / "data/matson/images"

    rows = list(csv.DictReader(open(root / args.split, newline="", encoding="utf-8")))
    st = {}
    for r in rows:
        f = img_dir / f"{r['id']}.jpg"
        if not f.exists():
            print(f"missing gt {r['id']}, skipping")
            continue
        st[r["id"]] = stats(load_lab(f)[0])

    by = lambda s: [r["id"] for r in rows if r["split"] == s and r["id"] in st]
    train, test = by("train"), by("test")

    # warmth bins = tertiles of mean b* on train only
    tb = np.array([st[i]["b"] for i in train])
    t1, t2 = np.quantile(tb, [1 / 3, 2 / 3])
    binof = lambda i: int(st[i]["b"] > t1) + int(st[i]["b"] > t2)
    centres = []
    for k in range(3):
        ids = [i for i in train if binof(i) == k]
        centres.append((np.mean([st[i]["a"] for i in ids]), np.mean([st[i]["b"] for i in ids])))

    print(f"warmth tertiles on train: b* <= {t1:.2f} cool, <= {t2:.2f} neutral, else warm")
    print(f"bin centres (a, b): " + ", ".join(f"({a:.2f}, {b:.2f})" for a, b in centres))
    for s in ("train", "val", "test"):
        ids = by(s)
        counts = np.bincount([binof(i) for i in ids], minlength=3)
        g = np.array([st[i]["green"] for i in ids])
        print(f"{s}: n={len(ids)} cool/neutral/warm={counts.tolist()} green>5%: {(g > 0.05).sum()} green>15%: {(g > 0.15).sum()}")

    ab = np.array([[st[i]["a"], st[i]["b"]] for i in train])
    print(f"train spread of image-mean ab: sd a={ab[:, 0].std():.2f} sd b={ab[:, 1].std():.2f}")

    # pilot: shift condunet_none output's mean ab to a bin centre, oracle vs random vs none
    pred_dir = root / args.pred
    rng = np.random.default_rng(args.seed)
    res = {"none": [], "oracle": [], "random": []}
    for i in test:
        pf = pred_dir / f"{i}.png"
        if not pf.exists():
            print(f"missing pred {i}, pilot stops here")
            return
        gt, size = load_lab(img_dir / f"{i}.jpg")
        pr, _ = load_lab(pf, size)
        pr[..., 0] = gt[..., 0]
        mean_ab = pr[..., 1:].reshape(-1, 2).mean(0)
        k = binof(i)
        wrong = rng.choice([j for j in range(3) if j != k])
        for name, kk in (("none", None), ("oracle", k), ("random", wrong)):
            q = pr.copy()
            if kk is not None:
                q[..., 1:] += np.array(centres[kk]) - mean_ab
            q = rgb2lab(np.clip(lab2rgb(q), 0, 1))  # same gamut clip as protocol.py
            res[name].append(np.sqrt(((q[..., 1:] - gt[..., 1:]) ** 2).sum(-1)).mean())

    print(f"pilot on test, n={len(test)} (none should be ~12.81, the committed protocol score)")
    for name, v in res.items():
        print(f"{name}: dE_ab {np.mean(v):.2f}")
    try:
        from scipy.stats import wilcoxon
        for x, y in (("oracle", "none"), ("random", "none"), ("oracle", "random")):
            d = np.array(res[x]) - np.array(res[y])
            print(f"{x} vs {y}: {d.mean():+.2f} p={wilcoxon(d).pvalue:.3g}")
    except ImportError:
        print("no scipy, skipping wilcoxon")


if __name__ == "__main__":
    main()
