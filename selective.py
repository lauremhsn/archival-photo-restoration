"""ensemble hue disagreement -> where to stop colouring. calibration vs the 60 deg line + error/coverage sweep."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import color

from condcolor.protocol import load_truth, recombine, split_ids

DEFAULT = ["condunet_real", "condunet_shuffled", "condunet_none",
           "condunet_r2_real", "condunet_r2_shuffled", "condunet_r2_none",
           "condunet_reflect_real", "condunet_reflect_shuffled", "condunet_reflect_none"]
FLOOR = 5.0
BINS = np.array([0, 10, 20, 30, 45, 60, 90, 120, 180])
TAUS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180]
INK2, GRID, BLUE, RED = "#52514e", "#e6e5e1", "#2a78d6", "#e34948"


def hue(ab):
    return np.degrees(np.arctan2(ab[..., 1], ab[..., 0]))


def hdiff(h1, h2):
    d = np.abs(h1 - h2) % 360
    return np.minimum(d, 360 - d)


def de_clipped(lab_t, ab):
    lab = np.concatenate([lab_t[..., :1], ab], axis=2)
    out = color.rgb2lab(np.clip(color.lab2rgb(lab), 0, 1))
    return float(np.sqrt(((out[..., 1:] - lab_t[..., 1:]) ** 2).sum(-1)).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--members", nargs="+", default=DEFAULT)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    members = [m for m in args.members if Path(f"outputs/{m}").exists()]
    if len(members) < 2:
        raise SystemExit(f"need at least 2 member folders in outputs/, found {members}")
    print(f"{len(members)} members: {', '.join(members)}")
    ids = split_ids("test")

    cal_err = np.zeros(len(BINS) - 1)
    cal_n = np.zeros(len(BINS) - 1)
    per_img = []  # (id, {name: dE})
    for n, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        abs_ = []
        for m in members:
            pred = np.asarray(Image.open(f"outputs/{m}/{iid}.png").convert("RGB"), dtype=np.float32) / 255.0
            _, lab_t, lab_o = recombine(truth, pred)
            abs_.append(lab_o[..., 1:])
        abs_ = np.stack(abs_)  # k,h,w,2
        c = np.hypot(abs_[..., 0], abs_[..., 1])
        th = np.radians(hue(abs_))
        vec = (c[..., None] * np.stack([np.cos(th), np.sin(th)], -1)).sum(0)
        r = np.hypot(vec[..., 0], vec[..., 1]) / np.maximum(c.sum(0), 1e-6)
        spread = np.degrees(np.sqrt(-2 * np.log(np.clip(r, 1e-6, 1))))  # circular sd, chroma weighted

        # calibration: mean member hue error vs spread, where truth + members have chroma
        ct = np.hypot(lab_t[..., 1], lab_t[..., 2])
        ok = (ct >= FLOOR) & (c.min(0) >= FLOOR)
        herr = hdiff(hue(abs_), hue(lab_t[..., 1:])[None]).mean(0)
        b = np.clip(np.digitize(spread[ok], BINS) - 1, 0, len(BINS) - 2)
        np.add.at(cal_err, b, herr[ok])
        np.add.at(cal_n, b, 1)

        mean_ab = abs_.mean(0)
        row = {f"member:{m}": de_clipped(lab_t, abs_[k]) for k, m in enumerate(members)}
        row["ensemble_mean"] = de_clipped(lab_t, mean_ab)
        for t in TAUS:
            row[f"tau{t}"] = de_clipped(lab_t, np.where((spread <= t)[..., None], mean_ab, 0))
            row[f"cov{t}"] = float((spread <= t).mean())
        per_img.append((iid, row))
        if n % 10 == 0:
            print(f"{n}/{len(ids)}")

    keys = list(per_img[0][1])
    M = {k: np.array([r[k] for _, r in per_img]) for k in keys}

    # pick tau on one half of the images, score on the other, swap. no tuning on what we report
    rng = np.random.default_rng(693)
    order = rng.permutation(len(ids))
    halves = [order[: len(ids) // 2], order[len(ids) // 2:]]
    picked, crossfit = [], np.zeros(len(ids))
    for a, bb in ((0, 1), (1, 0)):
        t = min(TAUS, key=lambda t: M[f"tau{t}"][halves[a]].mean())
        picked.append(t)
        crossfit[halves[bb]] = M[f"tau{t}"][halves[bb]]

    print(f"\ncalibration (mean member hue error by ensemble hue spread, chroma >= {FLOOR}):")
    for i in range(len(BINS) - 1):
        if cal_n[i]:
            print(f"spread {BINS[i]}-{BINS[i + 1]} deg: hue err {cal_err[i] / cal_n[i]:.1f} deg, {100 * cal_n[i] / cal_n.sum():.1f}% of px")
    print(f"\ndE_ab on {len(ids)} test images:")
    best_member = min(members, key=lambda m: M[f"member:{m}"].mean())
    for m in members:
        print(f"{m}: {M[f'member:{m}'].mean():.2f}")
    print(f"ensemble mean (full colour): {M['ensemble_mean'].mean():.2f}")
    for t in TAUS:
        print(f"grey where spread > {t} deg: {M[f'tau{t}'].mean():.2f} (colours {100 * M[f'cov{t}'].mean():.0f}% of px)")
    print(f"cross-fit selective (tau picked per half: {picked}): {crossfit.mean():.2f}")
    try:
        from scipy.stats import wilcoxon
        for name, v in (("ensemble mean", M["ensemble_mean"]), ("cross-fit selective", crossfit)):
            d = v - M[f"member:{best_member}"]
            print(f"{name} vs best member ({best_member}): {d.mean():+.2f} p={wilcoxon(d).pvalue:.3g}")
    except ImportError:
        print("no scipy, skipping wilcoxon")

    out = Path(f"results/selective{args.tag}_test.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + keys + ["crossfit"])
        for (iid, r), cf in zip(per_img, crossfit):
            w.writerow([iid] + [f"{r[k]:.4f}" for k in keys] + [f"{cf:.4f}"])
    print(f"wrote {out}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    mids = [(BINS[i] + BINS[i + 1]) / 2 for i in range(len(BINS) - 1) if cal_n[i]]
    errs = [cal_err[i] / cal_n[i] for i in range(len(BINS) - 1) if cal_n[i]]
    ax[0].plot(mids, errs, "o-", color=BLUE, lw=2, ms=6)
    ax[0].axhline(60, color=RED, lw=1, ls="--")
    ax[0].text(ax[0].get_xlim()[1], 61, "60°: grey wins above this", ha="right", va="bottom", fontsize=8, color=INK2)
    ax[0].set_xlabel("ensemble hue spread (deg)", fontsize=9, color=INK2)
    ax[0].set_ylabel("mean member hue error (deg)", fontsize=9, color=INK2)
    cov = [100 * M[f"cov{t}"].mean() for t in TAUS]
    err = [M[f"tau{t}"].mean() for t in TAUS]
    ax[1].plot(cov, err, "o-", color=BLUE, lw=2, ms=6, label="ensemble, grey where unsure")
    ax[1].axhline(M[f"member:{best_member}"].mean(), color=INK2, lw=1, ls=":", label=f"best single ({best_member})")
    ax[1].axhline(M["ensemble_mean"].mean(), color=BLUE, lw=1, ls="--", label="ensemble, full colour")
    ax[1].set_xlabel("% of pixels coloured", fontsize=9, color=INK2)
    ax[1].set_ylabel(f"mean dE_ab, {len(ids)} test images", fontsize=9, color=INK2)
    ax[1].legend(fontsize=7, frameon=False)
    for a in ax:
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(f"figures/selective{args.tag}.png", dpi=200)
    print(f"wrote figures/selective{args.tag}.png")


if __name__ == "__main__":
    main()
