"""Learning curve (#26): test dE_ab vs number of training images.

Trains the reflect-padding conditioned UNet (no token) on nested subsets of the train split
(100 / 200 / 400 / all 456), each with the same optimiser-step budget (1710 = 30 epochs of the
full split, the reflect setting) and the same validation cadence; best checkpoint by val dE_ab.
Then predicts the 57 test images with real captions, scores them through condcolor.protocol, and
plots dE_ab against training size (log x) with the grey baseline for reference.

Resumable: finished runs are skipped, an interrupted run resumes from last.pt. Safe to rerun.

Writes results/learning_curve.csv and figures/learning_curve.png.

Usage
  python -m condcolor.learning_curve            # train what's missing, then evaluate + plot
  python -m condcolor.learning_curve --eval-only
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from condcolor.compare import bootstrap_ci, load

SIZES = [100, 200, 400, 456]
STEPS = 1710
PY = sys.executable


def run_name(n):
    return f"lc_{n}"


def sh(*cmd):
    print(">", " ".join(cmd), flush=True)
    subprocess.run([PY, "-m", *cmd], check=True)


def train(n):
    run = run_name(n)
    if (Path("outputs/train") / run / "log.csv").exists():
        print(f"{run}: already trained, skipping", flush=True)
        return
    cmd = ["condcolor.train", "--run", run, "--train-size", str(n), "--steps", str(STEPS)]
    if (Path("checkpoints") / run / "last.pt").exists():
        cmd.append("--resume")
    sh(*cmd)


def evaluate(n):
    run = run_name(n)
    if not (Path("results") / f"{run}_real_test.csv").exists():
        sh("condcolor.predict", f"checkpoints/{run}/best.pt", "--split", "test", "--captions", "real")
        sh("condcolor.protocol", f"outputs/{run}_real")
    return load(f"{run}_real", "test")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if not args.eval_only:
        for n in SIZES:
            train(n)
    scores = {n: evaluate(n) for n in SIZES}
    grey = load("grey_reference", "test")
    ids = sorted(grey)

    rows = []
    full = scores[SIZES[-1]]
    print(f"\ntest dE_ab vs training size (grey {np.mean(list(grey.values())):.2f})")
    for n in SIZES:
        v = np.array([scores[n][i] for i in ids])
        lo, hi = bootstrap_ci(v)
        row = {"train_size": n, "dE_ab": round(float(v.mean()), 3), "ci_lo": round(float(lo), 3),
               "ci_hi": round(float(hi), 3)}
        if n != SIZES[-1]:  # paired vs the full set: what the extra data bought
            d = np.array([scores[n][i] - full[i] for i in ids])
            row.update({"diff_vs_full": round(float(d.mean()), 3), "p_wilcoxon_vs_full": float(f"{wilcoxon(d).pvalue:.3g}")})
        rows.append(row)
        print("  " + "  ".join(f"{k} {v}" for k, v in row.items()))

    out = Path("results/learning_curve.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    x = [r["train_size"] for r in rows]
    y = [r["dE_ab"] for r in rows]
    err = [[r["dE_ab"] - r["ci_lo"] for r in rows], [r["ci_hi"] - r["dE_ab"] for r in rows]]
    ax.errorbar(x, y, yerr=err, fmt="o-", color="#2a78d6", lw=2, capsize=3, label="conditioned UNet (reflect)")
    ax.axhline(np.mean(list(grey.values())), color="#52514e", ls=":", lw=1, label="grey baseline")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in x])
    ax.set_xlabel("training images (log scale)")
    ax.set_ylabel("test dE_ab, 57 images (lower is better)")
    ax.set_title(f"Learning curve, same {STEPS}-step budget per run", fontsize=10)
    ax.grid(color="#e6e5e1", lw=0.8)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("figures/learning_curve.png", dpi=150)
    print(f"wrote {out} and figures/learning_curve.png")


if __name__ == "__main__":
    main()
