"""continuous-cast sig17 vs shifting the plain fine-tune, per bit level. paired wilcoxon, bonferroni, plus the figure."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from condcolor.protocol import split_ids

KS = [2, 4, 8, 16, 32, 64]
BLUE, GREY, INK2, GRID = "#2a78d6", "#9a9893", "#52514e", "#e6e5e1"


def load(name, ids):
    d = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/{name}_test.csv", encoding="utf-8"))}
    return np.array([d[i] for i in ids])


def main():
    ids = split_ids("test")
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    shift = {r["id"]: r for r in csv.DictReader(open("results/bits_test.csv", encoding="utf-8")) if r["model"] == "sig17ft_none"}
    S = {k: np.array([float(shift[i][k]) for i in ids]) for k in ["none"] + [f"k{k}" for k in KS] + ["exact"]}
    T = {k: load(f"sig17ft_cast_{k}", ids) for k in ["none"] + [f"k{k}" for k in KS] + ["exact", "token3", "k8_wrong"]}

    tests = [(f"trained vs shifted, {k}", T[k], S[k]) for k in [f"k{k}" for k in KS] + ["exact"]]
    tests += [("trained k2 vs trained none", T["k2"], T["none"]),
              ("trained k8 vs trained none", T["k8"], T["none"]),
              ("wrong codeword vs none", T["k8_wrong"], T["none"]),
              ("trained exact vs shifted exact ceiling", T["exact"], S["exact"]),
              ("cast model token3 vs dedicated token model", T["token3"], load("sig17ft_token_oracle", ids)),
              ("cast model none vs plain fine-tune", T["none"], load("sig17ft_none", ids))]
    alpha = 0.05 / len(tests)
    print(f"n={len(ids)}, {len(tests)} tests, bonferroni alpha={alpha:.4f}")
    for what, x, y in tests:
        d = x - y
        p = wilcoxon(d).pvalue
        print(f"{what}: {x.mean():.2f} vs {y.mean():.2f}, {d.mean():+.2f} p={p:.2g}{' *' if p < alpha else ''}"
              f" | non-autochrome {d[na].mean():+.2f} p={wilcoxon(d[na]).pvalue:.2g}")

    gap = S["none"].mean() - S["exact"].mean()
    print(f"\nshare of the shift gap ({S['none'].mean():.2f} -> {S['exact'].mean():.2f}) closed, from the plain fine-tune:")
    for k in KS:
        print(f"{np.log2(k):.0f} bits: shifted {100 * (S['none'].mean() - S[f'k{k}'].mean()) / gap:.0f}%, "
              f"trained {100 * (S['none'].mean() - T[f'k{k}'].mean()) / gap:.0f}%")

    grey = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open("results/grey_reference_test.csv"))}
    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs = [0] + [np.log2(k) for k in KS]
    xe = xs[-1] + 1.2
    for D, c, lab, n0 in ((S, GREY, "plain fine-tune, output shifted", "none"), (T, BLUE, "trained on the cast", "none")):
        ys = [D[n0].mean()] + [D[f"k{k}"].mean() for k in KS]
        ax.plot(xs, ys, "o-", color=c, lw=2, ms=6, label=lab)
        ax.plot([xs[-1], xe], [ys[-1], D["exact"].mean()], ":", color=c, lw=1.5)
        ax.plot(xe, D["exact"].mean(), "o", mfc="white", mec=c, mew=2, ms=7)
    ax.axhline(np.mean([grey[i] for i in ids]), color=INK2, lw=1, ls="--", label="grey")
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
    fig.savefig("figures/cast_curve.png", dpi=200)
    print("wrote figures/cast_curve.png")


if __name__ == "__main__":
    main()
