"""every model vs grey on the same test ids: table + ranking figure. replaces the old plot_ranking.py."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from condcolor.protocol import split_ids

MODELS = [
    "condunet_real", "condunet_shuffled", "condunet_none",
    "condunet_r2_real", "condunet_r2_shuffled", "condunet_r2_none",
    "condunet_reflect_real", "condunet_reflect_shuffled", "condunet_reflect_none",
    "grey_reference",
    "eccv16", "eccv16_pre", "siggraph17", "siggraph17_pre",
    "sd768_real", "sd768_shuffled", "sd768_none", "sd768_generic",
    "ddcolor_paper", "ddcolor_modelscope"
]
REF = "grey_reference"
COL = {"beats grey": "#2a78d6", "loses to grey": "#e34948", "indistinguishable": "#a8a6a0", "reference": "#52514e"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def load(name):
    with open(Path("results") / f"{name}_test.csv", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def main():
    ids = split_ids("test")
    data = {}
    for m in MODELS:
        d = load(m)
        if set(d) != set(ids):
            raise SystemExit(f"{m} isn't on the same {len(ids)} test ids, rescore it first")
        data[m] = d

    k = len(MODELS) - 1
    alpha = 0.05 / k
    g = np.array([float(data[REF][i]["delta_e_ab"]) for i in ids])
    rows = []
    for m in MODELS:
        e = np.array([float(data[m][i]["delta_e_ab"]) for i in ids])
        s = np.array([float(data[m][i]["ssim"]) for i in ids])
        cp = np.array([float(data[m][i]["colourfulness_pred"]) for i in ids])
        cr = np.array([float(data[m][i]["colourfulness_ref"]) for i in ids])
        row = {"model": m, "dE_ab": e.mean(), "ssim": s.mean(), "colourful_pct": 100 * cp.mean() / cr.mean()}
        if m == REF:
            row.update(diff_vs_grey=0.0, p=float("nan"), verdict="reference")
        else:
            p = wilcoxon(e - g).pvalue
            row.update(diff_vs_grey=(e - g).mean(), p=p,
                       verdict="indistinguishable" if p >= alpha else ("beats grey" if e.mean() < g.mean() else "loses to grey"))
        rows.append(row)
    rows.sort(key=lambda r: r["dE_ab"])

    out = Path("results/ranking_test.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "dE_ab", "ssim", "colourful_pct", "diff_vs_grey", "wilcoxon_p", "verdict"])
        for r in rows:
            w.writerow([r["model"], f"{r['dE_ab']:.2f}", f"{r['ssim']:.4f}", f"{r['colourful_pct']:.1f}",
                        f"{r['diff_vs_grey']:+.2f}", f"{r['p']:.3g}", r["verdict"]])

    print(f"n={len(ids)} test images, {k} tests vs grey, bonferroni alpha={alpha:.4f}")
    for r in rows:
        tail = "" if r["model"] == REF else f" {r['diff_vs_grey']:+.2f} p={r['p']:.3g} {r['verdict']}"
        print(f"{r['model']}: dE_ab {r['dE_ab']:.2f} ssim {r['ssim']:.4f} colourful {r['colourful_pct']:.1f}%{tail}")
    best_ssim = max(rows, key=lambda r: r["ssim"])["model"]
    print(f"highest ssim: {best_ssim}")
    print(f"wrote {out}")

    fig, ax = plt.subplots(figsize=(8, 0.34 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.barh(yi, r["dE_ab"], height=0.62, color=COL[r["verdict"]])
        ax.text(r["dE_ab"] + 0.2, yi, f"{r['dE_ab']:.2f}", va="center", fontsize=8, color=INK2)
    ax.axvline(g.mean(), color=INK2, lw=1, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([r["model"] for r in rows], fontsize=8, color=INK)
    ax.set_xlabel(f"mean dE_ab on {len(ids)} test images (lower is better)", fontsize=9, color=INK2)
    ax.set_xlim(0, max(r["dE_ab"] for r in rows) * 1.1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[v]) for v in COL]
    ax.legend(handles, [f"{v} (Bonferroni p<{alpha:.4f})" if v in ("beats grey", "loses to grey") else v for v in COL],
              fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig("figures/model_ranking.png", dpi=200)
    print("wrote figures/model_ranking.png")


if __name__ == "__main__":
    main()
