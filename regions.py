"""one global cast vs a few slic regions from the grey, each with its true mean or nearest codeword."""
import argparse
import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import color
from skimage.segmentation import slic

from bits import kmeans
from condcolor.protocol import load_truth, recombine, split_ids

RS = [1, 2, 4, 8, 16]
KS = [4, 8, 16]
SMALL = 256
COLS = ["#52514e", "#2a78d6", "#2e9e6b", "#e34948", "#9a9893"]
INK2, GRID = "#52514e", "#e6e5e1"


def segments(L, r):
    h, w = L.shape
    if r == 1:
        return np.zeros((h, w), int)
    s = SMALL / max(h, w)
    small = np.asarray(Image.fromarray(L.astype(np.float32)).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR))
    seg = slic(small, n_segments=r, compactness=10, channel_axis=None, start_label=0)
    return np.asarray(Image.fromarray(seg.astype(np.int32)).resize((w, h), Image.NEAREST)).astype(int)


def region_means(ab, seg):
    n = seg.max() + 1
    cnt = np.bincount(seg.ravel(), minlength=n).astype(float)
    a = np.bincount(seg.ravel(), ab[..., 0].ravel(), minlength=n) / np.maximum(cnt, 1)
    b = np.bincount(seg.ravel(), ab[..., 1].ravel(), minlength=n) / np.maximum(cnt, 1)
    return np.stack([a, b], 1)


def de_after(lab_t, ab):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb = np.clip(color.lab2rgb(np.concatenate([lab_t[..., :1], ab], 2)), 0, 1)
    lab = color.rgb2lab(rgb)
    return float(np.sqrt(((lab[..., 1:] - lab_t[..., 1:]) ** 2).sum(-1)).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sig17ft_none")
    args = p.parse_args()

    print("building region codebooks on train")
    pool = {r: [] for r in RS}
    for n_, iid in enumerate(split_ids("train"), 1):
        lab = color.rgb2lab(load_truth(iid))
        for r in RS:
            pool[r].append(region_means(lab[..., 1:], segments(lab[..., 0], r)))
        if n_ % 100 == 0:
            print(f"  {n_} train")
    books = {(r, k): kmeans(np.concatenate(pool[r]), k) for r in RS for k in KS}

    ids = split_ids("test")
    names = [f"r{r}_k{k}" for r in RS for k in KS] + [f"r{r}_exact" for r in RS]
    E = {n: [] for n in names + ["none"]}
    nseg = {r: [] for r in RS}
    for n_, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        pred = np.asarray(Image.open(f"outputs/{args.model}/{iid}.png").convert("RGB"), dtype=np.float32) / 255.0
        _, lab_t, lab_o = recombine(truth, pred)
        ab = lab_o[..., 1:]
        E["none"].append(float(np.sqrt(((ab - lab_t[..., 1:]) ** 2).sum(-1)).mean()))
        for r in RS:
            seg = segments(lab_t[..., 0], r)
            nseg[r].append(seg.max() + 1)
            tm, pm = region_means(lab_t[..., 1:], seg), region_means(ab, seg)
            E[f"r{r}_exact"].append(de_after(lab_t, ab + (tm - pm)[seg]))
            for k in KS:
                c = books[(r, k)]
                q = c[np.argmin(((tm[:, None] - c[None]) ** 2).sum(-1), 1)]
                E[f"r{r}_k{k}"].append(de_after(lab_t, ab + (q - pm)[seg]))
        if n_ % 10 == 0:
            print(f"{n_}/{len(ids)}")
    E = {k: np.array(v) for k, v in E.items()}

    print(f"\n{args.model}, no hint: {E['none'].mean():.2f}")
    print("regions (actual mean count), K, total bits -> dE_ab")
    rows = []
    for r in RS:
        nr = np.mean(nseg[r])
        for k in KS:
            bits = nr * np.log2(k)
            rows.append((r, nr, k, bits, E[f"r{r}_k{k}"].mean()))
            print(f"R={r} ({nr:.1f}) K={k}: {bits:.1f} bits -> {E[f'r{r}_k{k}'].mean():.2f}")
        print(f"R={r} ({nr:.1f}) exact -> {E[f'r{r}_exact'].mean():.2f}")

    print("\nbest dE_ab within each bit budget:")
    for budget in (2, 4, 8, 16, 32, 64):
        ok = [x for x in rows if x[3] <= budget + 1e-9]
        if ok:
            b = min(ok, key=lambda x: x[4])
            print(f"<= {budget} bits: R={b[0]} K={b[2]} ({b[3]:.1f} bits) -> {b[4]:.2f}")

    Path("results").mkdir(exist_ok=True)
    with open(f"results/regions_{args.model}_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "none"] + names)
        for j, iid in enumerate(ids):
            w.writerow([iid, f"{E['none'][j]:.4f}"] + [f"{E[n][j]:.4f}" for n in names])
    print(f"wrote results/regions_{args.model}_test.csv")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for r, c in zip(RS, COLS):
        pts = [x for x in rows if x[0] == r]
        ax.plot([x[3] for x in pts], [x[4] for x in pts], "o-", color=c, lw=2, ms=6, label=f"{r} region{'s' if r > 1 else ''}")
    ax.axhline(E["none"].mean(), color=INK2, lw=1, ls=":", label="no hint")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("total bits from the archivist (regions x log2 K)", fontsize=9, color=INK2)
    ax.set_ylabel("mean dE_ab, 57 test images", fontsize=9, color=INK2)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(f"figures/regions_{args.model}.png", dpi=200)
    print(f"wrote figures/regions_{args.model}.png")


if __name__ == "__main__":
    main()
