"""session-matched flip noise: paired tests, family fixed before running."""
import csv

import numpy as np
from scipy.stats import wilcoxon

Q = "results/questions_cast64_perimage.npz"
TESTS = []
for nz in ("sflip0.1", "sflip0.2"):
    TESTS += [
        (f"bayes 6q vs one-shot, {nz}", ("bayes_info", nz, 6), ("oneshot", nz, None)),
        (f"bayes 8q vs one-shot, {nz}", ("bayes_info", nz, 8), ("oneshot", nz, None)),
        (f"bayes 8q vs 6q, {nz}", ("bayes_info", nz, 8), ("bayes_info", nz, 6)),
        (f"bayes vs balanced, 8q, {nz}", ("bayes_info", nz, 8), ("balanced", nz, 8)),
    ]


def get(z, s, nz, q):
    v = z[f"{s}_{nz}"]
    return v if q is None else v[:, q - 1]


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    z = np.load(Q)
    ids = [str(i) for i in z["ids"]]
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    alpha = 0.05 / len(TESTS)
    print(f"{Q}: n={len(ids)}, {len(TESTS)} tests, bonferroni alpha={alpha:.4f}")
    for what, a, b in TESTS:
        x, y = get(z, *a), get(z, *b)
        d = x - y
        lo, hi = boot_ci(d)
        p = wilcoxon(d).pvalue
        dn = d[na]
        print(f"{what}: {x.mean():.2f} vs {y.mean():.2f}, {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
              f" p={p:.2g}{' *' if p < alpha else ''} | non-autochrome {dn.mean():+.2f} p={wilcoxon(dn).pvalue:.2g}")


if __name__ == "__main__":
    main()
