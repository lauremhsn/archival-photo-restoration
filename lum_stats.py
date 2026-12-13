"""brightness model vs cast model, paired wilcoxon + bootstrap ci, bonferroni."""
import csv
import glob
import sys

import numpy as np
from scipy.stats import wilcoxon

from condcolor.protocol import split_ids

PAIRS = [
    ("sig17ft_lum_best8", "sig17ft_cast_best8", "best of 8"),
    ("sig17ft_lum_best64", "sig17ft_cast_best64", "best of 64"),
    ("sig17ft_lum_exact", "sig17ft_cast_exact", "exact"),
    ("sig17ft_lum_k64", "sig17ft_cast_k64", "k64"),
]


def load(name, ids):
    d = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/{name}_test.csv", encoding="utf-8"))}
    return np.array([d[i] for i in ids])


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    names = {n for a, b, _ in PAIRS for n in (a, b)}
    missing = sorted(n for n in names if not glob.glob(f"results/{n}_test.csv"))
    if missing:
        print("missing:", ", ".join(missing))
        print("cast files i see:", ", ".join(sorted(glob.glob("results/*cast*_test.csv"))) or "none")
        sys.exit(1)
    ids = split_ids("test")
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    alpha = 0.05 / len(PAIRS)
    print(f"n={len(ids)}, {len(PAIRS)} tests, bonferroni alpha={alpha:.4f}")
    for a, b, what in PAIRS:
        x, y = load(a, ids), load(b, ids)
        d = x - y
        lo, hi = boot_ci(d)
        p = wilcoxon(d).pvalue
        dn = d[na]
        print(f"lum vs cast, {what}: {x.mean():.2f} vs {y.mean():.2f}, {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
              f" p={p:.2g}{' *' if p < alpha else ''} | non-autochrome {dn.mean():+.2f} p={wilcoxon(dn).pvalue:.2g}")


if __name__ == "__main__":
    main()
