"""Cast-token contrasts (#32): paired Wilcoxon signed-rank on per-image test dE_ab, Bonferroni
over the whole family, on all test images and on the non-autochrome subset (autochromes skew
warm, #31).

Needs results/condunet_cast_<real|shuffled>_<oracle|wrong|none>_test.csv (condcolor.protocol)
and results/condunet_reflect_real_test.csv.

Usage
  python -m condcolor.cast_stats
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from condcolor.compare import bootstrap_ci, load
from condcolor.data import SPLIT

OUT = Path("results/condunet_cast_stats.csv")
SHIFT_BAR = 11.32  # #34 pilot: reflect no-caption output shifted to the oracle token's bin centre

# (A, B, question) -- diff = B - A, so positive means A is better
FAMILY = [
    ("cast_real_oracle", "cast_real_wrong", "responds to the token (oracle vs wrong)"),
    ("cast_real_oracle", "cast_real_none", "worth of one word (oracle vs none)"),
    ("cast_shuffled_oracle", "cast_shuffled_wrong", "oracle vs wrong, shuffled captions"),
    ("cast_shuffled_oracle", "cast_shuffled_none", "oracle vs none, shuffled captions"),
    ("cast_real_oracle", "cast_shuffled_oracle", "worth of the title, with token"),
    ("cast_real_none", "cast_shuffled_none", "worth of the title, no token (#18 replication)"),
    ("cast_real_oracle", "reflect_real", "token model vs reflect model (both real captions)"),
]


def name(short):
    return "condunet_" + short


def main():
    with open(SPLIT, encoding="utf-8") as f:
        auto = {r["id"]: r["autochrome"] == "1" for r in csv.DictReader(f) if r["split"] == "test"}
    subsets = {"all": sorted(auto), "non_autochrome": sorted(i for i, a in auto.items() if not a)}
    conds = sorted({c for a, b, _ in FAMILY for c in (a, b)})
    data = {c: load(name(c), "test") for c in conds}
    m = len(FAMILY)

    rows = []
    for sub, ids in subsets.items():
        print(f"\n== {sub} (n={len(ids)}) ==  mean dE_ab, lower is better")
        for c in conds:
            print(f"  {c:<22}{np.mean([data[c][i] for i in ids]):7.2f}")
        o = np.mean([data["cast_real_oracle"][i] for i in ids])
        print(f"  shift bar (#34, all 57): {SHIFT_BAR:.2f}  -> learned oracle {o:.2f} "
              f"({'beats' if o < SHIFT_BAR else 'does NOT beat'} it)")
        print(f"  paired Wilcoxon, Bonferroni x{m} (diff = B - A; positive = A better)")
        for a, b, q in FAMILY:
            d = np.array([data[b][i] - data[a][i] for i in ids])
            p = wilcoxon(d).pvalue
            lo, hi = bootstrap_ci(d)
            p_b = min(1.0, p * m)
            print(f"    {a} vs {b}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  A better on "
                  f"{int((d > 0).sum())}/{len(d)}  p={p:.2g}  p_bonf={p_b:.2g}{' *' if p_b < 0.05 else ''}"
                  f"   ({q})")
            rows.append({"subset": sub, "n": len(ids), "A": a, "B": b, "question": q,
                         "mean_A": round(float(np.mean([data[a][i] for i in ids])), 4),
                         "mean_B": round(float(np.mean([data[b][i] for i in ids])), 4),
                         "diff_B_minus_A": round(float(d.mean()), 4), "ci_lo": round(float(lo), 4),
                         "ci_hi": round(float(hi), 4), "A_better": int((d > 0).sum()),
                         "p_wilcoxon": float(f"{p:.4g}"), "p_bonferroni": float(f"{p_b:.4g}")})

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
