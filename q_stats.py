"""paired tests for twenty questions, one row per photo (seeds already averaged). bayes = info-gain variant."""
import argparse
import csv

import numpy as np
from scipy.stats import wilcoxon


def ci(d, rng, n=10000):
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", default="results/questions_cast64_perimage.npz")
    args = p.parse_args()
    z = np.load(args.file)
    ids = [str(i) for i in z["ids"]]
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    one = lambda nz: z[f"oneshot_{nz}"]
    q = lambda s, nz, k: z[f"{s}_{nz}"][:, k - 1]
    tests = [
        ("bayes 6q vs one-shot, always right", q("bayes_info", "none", 6), one("none")),
        ("bayes 6q vs one-shot, 10% random", q("bayes_info", "flip0.1", 6), one("flip0.1")),
        ("bayes 6q vs one-shot, perceptual tau 1", q("bayes_info", "perc1", 6), one("perc1")),
        ("bayes 6q vs one-shot, perceptual tau 2", q("bayes_info", "perc2", 6), one("perc2")),
        ("bayes 8q vs one-shot, 10% random", q("bayes_info", "flip0.1", 8), one("flip0.1")),
        ("bayes 8q vs one-shot, perceptual tau 1", q("bayes_info", "perc1", 8), one("perc1")),
        ("bayes 8q vs one-shot, perceptual tau 2", q("bayes_info", "perc2", 8), one("perc2")),
        ("bayes 8q vs 6q, perceptual tau 1", q("bayes_info", "perc1", 8), q("bayes_info", "perc1", 6)),
        ("bayes 8q vs 6q, 10% random", q("bayes_info", "flip0.1", 8), q("bayes_info", "flip0.1", 6)),
        ("bayes vs balanced, 8q, perceptual tau 1", q("bayes_info", "perc1", 8), q("balanced", "perc1", 8)),
        ("bayes vs balanced, 8q, 10% random", q("bayes_info", "flip0.1", 8), q("balanced", "flip0.1", 8)),
        ("distortion-aware vs info gain, 6q, always right", q("bayes_risk", "none", 6), q("bayes_info", "none", 6)),
        ("distortion-aware vs info gain, 6q, perceptual tau 1", q("bayes_risk", "perc1", 6), q("bayes_info", "perc1", 6)),
        ("distortion-aware vs info gain, 6q, perceptual tau 2", q("bayes_risk", "perc2", 6), q("bayes_info", "perc2", 6)),
    ]
    alpha = 0.05 / len(tests)
    rng = np.random.default_rng(693)
    print(f"{args.file}: n={len(ids)}, {len(tests)} tests, bonferroni alpha={alpha:.4f}")
    for what, x, y in tests:
        d = x - y
        lo, hi = ci(d, rng)
        pv = wilcoxon(d).pvalue if np.any(d) else 1.0
        pn = wilcoxon(d[na]).pvalue if np.any(d[na]) else 1.0
        print(f"{what}: {x.mean():.2f} vs {y.mean():.2f}, {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] p={pv:.2g}"
              f"{' *' if pv < alpha else ''} | non-autochrome {d[na].mean():+.2f} p={pn:.2g}")


if __name__ == "__main__":
    main()
