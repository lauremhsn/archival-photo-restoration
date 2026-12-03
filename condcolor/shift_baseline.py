"""Post-hoc shift baseline for the cast token (#34 part 2), per image, paired with #32.

Training-free control: take a model's no-token output, shift its mean ab to the token's bin
centre (mean image ab of the train photos in that tertile), score dE_ab against the truth.
The shift and scoring are axis_probe.py's (Laure's pilot); this only adds per-image output,
the same "wrong" draw as predict.py, and paired tests against the learned token.

Writes results/<pred>_shift_<oracle|wrong>_test.csv and results/condunet_cast_shift_stats.csv.

Usage
  python -m condcolor.shift_baseline                              # #32 no-token outputs
  python -m condcolor.shift_baseline --pred condunet_none --no-stats   # reproduce the pilot
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from skimage.color import lab2rgb, rgb2lab

from axis_probe import load_lab
from condcolor import data
from condcolor.compare import bootstrap_ci, load
from condcolor.predict import token_keys
from condcolor.protocol import IMG_DIR, split_ids

RESULTS = Path("results")
TOKEN_CSV = Path("splits/cast_tokens.csv")


def centres():
    """Bin centres = mean (a, b) of the train images in each token class (as in axis_probe.py)."""
    with open(TOKEN_CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    return [np.array([np.mean([float(r[k]) for r in rows if r["token"] == t]) for k in ("a_mean", "b_mean")])
            for t in data.TOKENS]


def shift_scores(pred, ids, cen):
    """dE_ab per image: unshifted, shifted to the oracle centre, shifted to the 'wrong' centre."""
    oracle = token_keys(ids, "oracle")
    wrong = token_keys(ids, "wrong")  # same fixed draw as the learned 'wrong' cell in #32
    out = {"none": {}, "shift_oracle": {}, "shift_wrong": {}}
    for i, ko, kw in zip(ids, oracle, wrong):
        gt, size = load_lab(IMG_DIR / f"{i}.jpg")
        pr, _ = load_lab(Path("outputs") / pred / f"{i}.png", size)
        pr[..., 0] = gt[..., 0]
        mean_ab = pr[..., 1:].reshape(-1, 2).mean(0)
        for name, k in (("none", None), ("shift_oracle", ko), ("shift_wrong", kw)):
            q = pr.copy()
            if k is not None:
                q[..., 1:] += cen[k] - mean_ab
            q = rgb2lab(np.clip(lab2rgb(q), 0, 1))  # same gamut clip as protocol.py
            out[name][i] = float(np.sqrt(((q[..., 1:] - gt[..., 1:]) ** 2).sum(-1)).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default="condunet_cast_real_none")
    ap.add_argument("--no-stats", action="store_true", help="only print means (e.g. the pilot)")
    args = ap.parse_args()

    ids = split_ids("test")
    cen = centres()
    print("bin centres (a, b): " + ", ".join(f"{t} ({c[0]:.2f}, {c[1]:.2f})" for t, c in zip(data.TOKENS, cen)))
    res = shift_scores(args.pred, ids, cen)
    for name, v in res.items():
        print(f"{args.pred} {name:<13} dE_ab {np.mean(list(v.values())):.2f}")
    for name in ("shift_oracle", "shift_wrong"):
        with open(RESULTS / f"{args.pred}_{name}_test.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "delta_e_ab"])
            w.writerows([i, f"{res[name][i]:.6f}"] for i in ids)
    if args.no_stats:
        return

    learned = {t: load(f"condunet_cast_real_{t}", "test") for t in ("oracle", "wrong", "none")}
    conds = {"learned_oracle": learned["oracle"], "shift_oracle": res["shift_oracle"],
             "none": learned["none"], "learned_wrong": learned["wrong"], "shift_wrong": res["shift_wrong"]}
    # (A, B, question): diff = B - A, positive = A better
    family = [("learned_oracle", "shift_oracle", "learned token beats a global shift?"),
              ("shift_oracle", "none", "what the shift alone buys"),
              ("learned_oracle", "none", "what the learned token buys (#32)"),
              ("learned_wrong", "shift_wrong", "wrong word: learned vs shifted")]
    m = len(family)
    with open(data.SPLIT, encoding="utf-8") as f:
        auto = {r["id"]: r["autochrome"] == "1" for r in csv.DictReader(f)}
    rows = []
    for sub, sids in (("all", ids), ("non_autochrome", [i for i in ids if not auto[i]])):
        print(f"\n== {sub} (n={len(sids)}) ==")
        for c, v in conds.items():
            print(f"  {c:<15}{np.mean([v[i] for i in sids]):7.2f}")
        print(f"  paired Wilcoxon, Bonferroni x{m} (diff = B - A; positive = A better)")
        for a, b, q in family:
            d = np.array([conds[b][i] - conds[a][i] for i in sids])
            p = wilcoxon(d).pvalue
            lo, hi = bootstrap_ci(d)
            pb = min(1.0, p * m)
            print(f"    {a} vs {b}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  A better on {int((d > 0).sum())}/{len(d)}"
                  f"  p={p:.2g}  p_bonf={pb:.2g}{' *' if pb < 0.05 else ''}   ({q})")
            rows.append({"subset": sub, "n": len(sids), "A": a, "B": b, "question": q,
                         "mean_A": round(float(np.mean([conds[a][i] for i in sids])), 4),
                         "mean_B": round(float(np.mean([conds[b][i] for i in sids])), 4),
                         "diff_B_minus_A": round(float(d.mean()), 4), "ci_lo": round(float(lo), 4),
                         "ci_hi": round(float(hi), 4), "A_better": int((d > 0).sum()),
                         "p_wilcoxon": float(f"{p:.4g}"), "p_bonferroni": float(f"{pb:.4g}")})
    out = RESULTS / "condunet_cast_shift_stats.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
