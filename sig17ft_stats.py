"""#44 stats: fine-tuned siggraph17 vs grey, vs the unet, and its token contrasts. paired wilcoxon, bonferroni."""
import csv

import numpy as np
from scipy.stats import wilcoxon

from condcolor.protocol import split_ids

PAIRS = [
    ("sig17ft_none", "grey_reference", "fine-tuned vs grey"),
    ("sig17ft_none", "siggraph17", "fine-tuned vs zero-shot"),
    ("sig17ft_none", "condunet_real", "fine-tuned vs best unet"),
    ("sig17ft_token_oracle", "sig17ft_token_none", "one word (sig17)"),
    ("sig17ft_token_oracle", "sig17ft_token_wrong", "right vs wrong word (sig17)"),
    ("sig17ft_token_wrong", "sig17ft_token_none", "wrong word vs none (sig17)"),
    ("sig17ft_token_oracle", "condunet_cast_real_oracle", "sig17 oracle vs unet oracle"),
]


def load(name, ids):
    d = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/{name}_test.csv", encoding="utf-8"))}
    return np.array([d[i] for i in ids])


def main():
    ids = split_ids("test")
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open("splits/colour_split.csv", encoding="utf-8"))}
    na = np.array([auto[i] == "0" for i in ids])
    alpha = 0.05 / len(PAIRS)
    print(f"n={len(ids)}, {len(PAIRS)} tests, bonferroni alpha={alpha:.4f}")
    for a, b, what in PAIRS:
        x, y = load(a, ids), load(b, ids)
        d = x - y
        p = wilcoxon(d).pvalue
        dn = d[na]
        print(f"{what}: {x.mean():.2f} vs {y.mean():.2f}, {d.mean():+.2f} p={p:.2g}{' *' if p < alpha else ''}"
              f" | non-autochrome {dn.mean():+.2f} p={wilcoxon(dn).pvalue:.2g}")


if __name__ == "__main__":
    main()
