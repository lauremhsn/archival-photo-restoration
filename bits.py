"""how many bits is an archivist worth. shift the plain fine-tune to the oracle codeword out of K, exact mean = ceiling."""
import argparse
import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import wilcoxon
from skimage import color

from condcolor.protocol import load_truth, recombine, split_ids

KS = [1, 2, 4, 8, 16, 32, 64]
LEARNED = {"sig17ft_none": "sig17ft_token_oracle", "condunet_real": "condunet_cast_real_oracle"}
COLS = ["#2a78d6", "#e34948", "#2e9e6b", "#52514e"]
INK2, GRID = "#52514e", "#e6e5e1"


def kmeans(x, k, seed=693, restarts=10, iters=100):
    rng = np.random.default_rng(seed)
    best, best_c = np.inf, None
    for _ in range(restarts):
        c = [x[rng.integers(len(x))]]
        for _ in range(1, k):  # k-means++
            d = np.min(((x[:, None] - np.array(c)[None]) ** 2).sum(-1), 1)
            c.append(x[rng.choice(len(x), p=d / d.sum())])
        c = np.array(c)
        for _ in range(iters):
            lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), 1)
            new = np.array([x[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        sse = ((x - c[lab]) ** 2).sum()
        if sse < best:
            best, best_c = sse, c
    return best_c


def shifted_de(lab_t, ab, target):
    ab = ab + (target - ab.reshape(-1, 2).mean(0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb = np.clip(color.lab2rgb(np.concatenate([lab_t[..., :1], ab], 2)), 0, 1)
    lab = color.rgb2lab(rgb)
    return float(np.sqrt(((lab[..., 1:] - lab_t[..., 1:]) ** 2).sum(-1)).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["sig17ft_none", "condunet_real", "condunet_none"])
    args = p.parse_args()
    rows = list(csv.DictReader(open("splits/cast_tokens.csv", encoding="utf-8")))
    mean = {r["id"]: np.array([float(r["a_mean"]), float(r["b_mean"])]) for r in rows}
    train = np.array([mean[r["id"]] for r in rows if r["split"] == "train"])
    books = {k: kmeans(train, k) for k in KS}
    toks = sorted({r["token"] for r in rows})
    books["token"] = np.array([np.mean([mean[r["id"]] for r in rows if r["split"] == "train" and r["token"] == t], 0)
                               for t in toks])
    ids = split_ids("test")
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    names = ["none"] + [f"k{k}" for k in KS] + ["token", "exact"]

    E = {m: {n: [] for n in names} for m in args.models}
    for n_, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        tm = mean[iid]
        for m in args.models:
            pred = np.asarray(Image.open(f"outputs/{m}/{iid}.png").convert("RGB"), dtype=np.float32) / 255.0
            _, lab_t, lab_o = recombine(truth, pred)
            ab = lab_o[..., 1:]
            E[m]["none"].append(float(np.sqrt(((ab - lab_t[..., 1:]) ** 2).sum(-1)).mean()))
            for key in [f"k{k}" for k in KS] + ["token"]:
                c = books[int(key[1:]) if key != "token" else "token"]
                E[m][key].append(shifted_de(lab_t, ab, c[np.argmin(((c - tm) ** 2).sum(1))]))
            E[m]["exact"].append(shifted_de(lab_t, ab, tm))
        if n_ % 10 == 0:
            print(f"{n_}/{len(ids)}")
    E = {m: {n: np.array(v) for n, v in d.items()} for m, d in E.items()}
    grey = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open("results/grey_reference_test.csv"))}
    g = np.mean([grey[i] for i in ids])

    for m in args.models:
        print(f"\n{m}, dE_ab by bits of oracle cast (grey {g:.2f}):")
        print(f"0 bits, no shift: {E[m]['none'].mean():.2f}")
        print(f"0 bits, shifted to the train average: {E[m]['k1'].mean():.2f}")
        for k in KS[1:]:
            print(f"{np.log2(k):.0f} bits (K={k}): {E[m][f'k{k}'].mean():.2f}")
        print(f"{np.log2(3):.2f} bits, our 3 tokens: {E[m]['token'].mean():.2f}")
        print(f"exact mean (ceiling): {E[m]['exact'].mean():.2f}")
        if m in LEARNED and Path(f"results/{LEARNED[m]}_test.csv").exists():
            lv = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/{LEARNED[m]}_test.csv"))}
            print(f"learned token, trained to use it: {np.mean([lv[i] for i in ids]):.2f}")
        for a, b in (("k2", "none"), ("exact", "k8"), ("exact", "none")):
            d = E[m][a] - E[m][b]
            print(f"{a} vs {b}: {d.mean():+.2f} p={wilcoxon(d).pvalue:.2g} | non-autochrome {d[na].mean():+.2f}")

    with open("results/bits_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "id"] + names)
        for m in args.models:
            for j, iid in enumerate(ids):
                w.writerow([m, iid] + [f"{E[m][n][j]:.4f}" for n in names])
    print("\nwrote results/bits_test.csv")

    fig, ax = plt.subplots(figsize=(6.2, 4))
    xs = [0] + [np.log2(k) for k in KS[1:]]
    xe = np.log2(KS[-1]) + 1
    for m, c in zip(args.models, COLS):
        ys = [E[m]["none"].mean()] + [E[m][f"k{k}"].mean() for k in KS[1:]]
        ax.plot(xs, ys, "o-", color=c, lw=2, ms=6, label=m)
        ax.plot([xs[-1], xe], [ys[-1], E[m]["exact"].mean()], ":", color=c, lw=1.5)
        ax.plot(xe, E[m]["exact"].mean(), "D", color=c, ms=6)
        if m in LEARNED and Path(f"results/{LEARNED[m]}_test.csv").exists():
            lv = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/{LEARNED[m]}_test.csv"))}
            ax.plot(np.log2(3), np.mean([lv[i] for i in ids]), "*", color=c, ms=13, mec="white", mew=1)
    ax.axhline(g, color=INK2, lw=1, ls="--", label="grey")
    ax.plot([], [], "*", color=INK2, ms=11, label="3 words, model trained on them")
    ax.set_xticks(xs + [xe])
    ax.set_xticklabels([str(int(x)) for x in xs] + ["exact"])
    ax.set_xlabel("bits of colour cast from someone who saw the object", fontsize=9, color=INK2)
    ax.set_ylabel(f"mean dE_ab, {len(ids)} test images", fontsize=9, color=INK2)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig("figures/bits.png", dpi=200)
    print("wrote figures/bits.png")


if __name__ == "__main__":
    main()
