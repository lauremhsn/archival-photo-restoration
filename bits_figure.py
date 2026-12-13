"""one figure: test dE_ab against bits a person supplies, every method, coloured by where the info comes from."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from condcolor.protocol import split_ids

INK, INK2, GRID = "#191919", "#666666", "#e6e5e1"
KIND = {  # colour, marker
    "automatic": ("#257de0", "o"),
    "global pick (oracle index)": ("#f47230", "s"),
    "simulated questions": ("#00b894", "D"),
    "local, user points (oracle-directed)": ("#f2a600", "^"),
    "local, system points (colour only)": ("#ee7fac", "v"),
}
PART_SHADES = 8.33  # partner's unet, right shade of 6, from her shades stats
LABEL = {  # point index, dx, dy, ha
    "cast codeword, nearest": (0, 8, 0, "left"),
    "cast, best of 8 / 64": (0, -8, -12, "right"),
    "best of 64 + learned residual": (0, -8, -12, "right"),
    "region fixes (guided + propagation)": (-1, -4, -14, "right"),
    "learned clicks": (-1, -4, 8, "right"),
    "oracle 64-region pick": (0, -8, -3, "right"),
    "region fixes, system picks the region": (-1, 6, -4, "left"),
}


def mean(name, ids):
    p = Path(f"results/{name}_test.csv")
    if not p.exists():
        return None
    d = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(p, encoding="utf-8"))}
    return float(np.mean([d[i] for i in ids]))


def questions(strategy, noise, q):
    p = Path("results/questions_cast64.csv")
    if not p.exists():
        return None
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["strategy"] == strategy and r["noise"] == noise:
            return float(r[f"q{q}"])


def main():
    ids = split_ids("test")
    fams = [  # (label, kind, [(bits, value)])
        ("automatic (fine-tuned SIGGRAPH17)", "automatic", [(0, mean("sig17ft_none", ids))]),
        ("automatic + learned residual", "automatic", [(0, mean("fusenet_res_nodonor_auto", ids))]),
        ("cast codeword, nearest", "global pick (oracle index)",
         [(b, mean(f"sig17ft_cast_k{2 ** b}", ids)) for b in range(1, 7)]),
        ("cast, best of 8 / 64", "global pick (oracle index)",
         [(3, mean("sig17ft_cast_best8", ids)), (6, mean("sig17ft_cast_best64", ids))]),
        ("partner UNet, 6 shades", "global pick (oracle index)", [(np.log2(6), PART_SHADES)]),
        ("best of 64 + learned residual", "global pick (oracle index)", [(6, mean("fusenet_res", ids))]),
        ("Bayesian questions, perceptual noise", "simulated questions",
         [(q, questions("bayes_info", "perc1", q)) for q in (4, 6, 8)]),
        ("region fixes (guided + propagation)", "local, user points (oracle-directed)",
         [(6, mean("fusenet_res", ids))] + [(6 + 12 * n, mean(f"regedit2_fusenet_res_g24p_n{n}", ids)) for n in (1, 2, 5, 10)]),
        ("learned clicks", "local, user points (oracle-directed)",
         [(6, mean("sig17click_mask_rl1_p9_n0", ids))] + [(6 + 22 * n, mean(f"sig17click_mask_rl1_p9_errq_n{n}", ids)) for n in (1, 2, 5, 10)]),
        ("oracle 64-region pick", "local, user points (oracle-directed)", [(6 + 64 * np.log2(3), mean("pick_s64", ids))]),
        ("region fixes, system picks the region", "local, system points (colour only)",
         [(6, mean("fusenet_res", ids))] + [(6 + 6 * n, mean(f"regedit2_fusenet_res_g24p_dis_n{n}", ids)) for n in (1, 2, 5, 10)]),
    ]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    rows = []
    for label, kind, pts in fams:
        pts = [(b, v) for b, v in pts if v is not None]
        if not pts:
            print(f"skipped {label} (no results)")
            continue
        c, mk = KIND[kind]
        x, y = zip(*pts)
        ax.plot(x, y, "-", color=c, lw=2, marker=mk, ms=8, mec="white", mew=2, zorder=3)
        i, dx, dy, ha = LABEL.get(label, (-1, 6, 4, "left"))
        ax.annotate(label, (x[i], y[i]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK2, ha=ha)
        rows += [(label, kind, f"{b:.1f}", f"{v:.2f}") for b, v in pts]
    ax.axhline(15.12, color=INK2, lw=1, ls="--")
    ax.text(0.3, 15.3, "grey 15.12", fontsize=7.5, color=INK2)
    ax.set_xscale("symlog", linthresh=8)
    ax.set_xlim(-0.3, 260)
    ax.set_ylim(4.5, 15.6)
    ax.set_xticks([0, 2, 4, 6, 8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["0", "2", "4", "6", "8", "16", "32", "64", "128", "256"])
    ax.set_xlabel("bits supplied by a person per photo (global + local)", fontsize=9, color=INK2)
    ax.set_ylabel("mean test dE_ab, 57 photos", fontsize=9, color=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=2, ms=7, mec="white", mew=1.5) for c, m in KIND.values()]
    ax.legend(handles, list(KIND), fontsize=7.5, frameon=False, loc="center right", bbox_to_anchor=(1, 0.62))
    fig.text(0.01, 0.01, "Oracle picks and simulated answers are upper bounds, not human results. Lines join one method only.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/bits_curve.png", dpi=200)
    with open("results/bits_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "kind", "bits", "dE_ab"])
        w.writerows(rows)
    print("wrote figures/bits_curve.png and results/bits_curve.csv")


if __name__ == "__main__":
    main()
