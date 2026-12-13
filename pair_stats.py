"""paired wilcoxon + bootstrap ci for any result csvs. usage: python pair_stats.py --split test a1 b1 a2 b2 ...
--subset photo / hand: only photographic or only hand-coloured originals. --by-source: single names, error by source."""
import argparse
import csv

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

from condcolor.protocol import split_ids


def load(name, split, ids):
    d = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/{name}_{split}.csv", encoding="utf-8"))}
    return np.array([d[i] for i in ids])


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(d[rng.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="pairs: a b, tests a minus b")
    ap.add_argument("--split", default="test")
    ap.add_argument("--subset", choices=["photo", "hand"])
    ap.add_argument("--by-source", action="store_true")
    a = ap.parse_args()
    ids = split_ids(a.split)
    if a.subset or a.by_source:
        from finetune_sig17 import hand_coloured
        hc = hand_coloured()
    if a.by_source:
        hand = np.array([i in hc for i in ids])
        print(f"{a.split}: photographic n={(~hand).sum()}, hand-coloured n={hand.sum()}, mann-whitney")
        for x in a.names:
            v = load(x, a.split, ids)
            print(f"{x}: photographic {v[~hand].mean():.2f}, hand-coloured {v[hand].mean():.2f}, p={mannwhitneyu(v[~hand], v[hand]).pvalue:.2g}")
        return
    if len(a.names) % 2:
        raise SystemExit("give names in pairs")
    if a.subset:
        ids = [i for i in ids if (i in hc) == (a.subset == "hand")]
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    pairs = list(zip(a.names[::2], a.names[1::2]))
    alpha = 0.05 / len(pairs)
    print(f"{a.split}{' ' + a.subset if a.subset else ''}: n={len(ids)}, {len(pairs)} tests, bonferroni alpha={alpha:.4f}")
    for x, y in pairs:
        u, v = load(x, a.split, ids), load(y, a.split, ids)
        d = u - v
        lo, hi = boot_ci(d)
        p = wilcoxon(d).pvalue
        print(f"{x} vs {y}: {u.mean():.2f} vs {v.mean():.2f}, {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.2g}"
              f"{' *' if p < alpha else ''} | non-autochrome {d[na].mean():+.2f} p={wilcoxon(d[na]).pvalue:.2g}"
              f" | better on {int((d < 0).sum())}/{len(d)}")


if __name__ == "__main__":
    main()
