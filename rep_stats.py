"""paired tests for the representation experiments. bonferroni within each family, non-autochrome alongside."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from condcolor.protocol import split_ids

KS = [4, 8, 16, 64]


def col(path, name, ids):
    if not Path(path).exists():
        return None
    rows = {r["id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    return np.array([float(rows[i][name]) for i in ids])


def run(title, tests, na):
    tests = [t for t in tests if t[1] is not None and t[2] is not None]
    if not tests:
        print(f"\n{title}: nothing to test yet")
        return
    alpha = 0.05 / len(tests)
    print(f"\n{title}: {len(tests)} tests, bonferroni alpha={alpha:.4f}")
    for what, x, y in tests:
        d = x - y
        p = wilcoxon(d).pvalue if np.any(d) else 1.0
        pn = wilcoxon(d[na]).pvalue if np.any(d[na]) else 1.0
        print(f"{what}: {x.mean():.2f} vs {y.mean():.2f}, {d.mean():+.2f} p={p:.2g}{' *' if p < alpha else ''}"
              f" | non-autochrome {d[na].mean():+.2f} p={pn:.2g}")


def main():
    ids = split_ids("test")
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    lc = "results/lumcast_sig17ft_none_test.csv"
    bb = "results/brightness_bestof_test.csv"
    res = lambda n: col(f"results/{n}_test.csv", "delta_e_ab", ids)

    run("brightness vs global, nearest codeword", [
        (f"{r} vs global, {lab}", col(lc, f"{r}_{k}", ids), col(lc, f"global_{k}", ids))
        for r in ("linear", "bins2", "bins3") for k, lab in [(k, f"{int(np.log2(k))} bits") for k in KS] + [("exact", "exact")]], na)

    run("brightness vs global, best of K", [
        (f"{r} vs global, best of {k}", col(bb, f"{r}_best{k}", ids), col(bb, f"global_best{k}", ids))
        for r in ("linear", "bins2", "bins3") for k in (8, 64)], na)

    run("picking: learned vs designed", [
        ("mcl best of 8 vs cast best of 8", res("sig17mcl_k8_best"), res("sig17ft_cast_best8")),
        ("learned code best of 8 vs cast best of 8", res("sig17code_b3_anneal_best"), res("sig17ft_cast_best8")),
        ("learned code best of 64 vs cast best of 64", res("sig17code_b6_anneal_best"), res("sig17ft_cast_best64")),
        ("bins3 shifted best of 8 vs trained cast best of 8", col(bb, "bins3_best8", ids), res("sig17ft_cast_best8")),
        ("bins3 shifted best of 64 vs trained cast best of 64", col(bb, "bins3_best64", ids), res("sig17ft_cast_best64"))], na)


if __name__ == "__main__":
    main()
