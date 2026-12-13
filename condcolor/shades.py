"""Shades: split each cast word (#32) into two, so the hint also covers green <-> red.

The words come from mean b* only, but the photos' mean a* varies almost as much. Inside each
word, the train photos' mean (a, b) is split in two by k-means; every photo gets the nearer
centre of its own word. Centres use the train split only. Lower-a* shade = "green", other = "plain".

  python -m condcolor.shades derive       # -> splits/cast_shades.csv
  python -m condcolor.train --run condunet_shades --tokens --shades \\
      --init-from checkpoints/condunet_reflect/best.pt --epochs 15      # same recipe as condunet_cast
  python -m condcolor.shades evaluate     # predict + score + control + tests -> results/condunet_shades_stats.csv
  python -m condcolor.shades figure       # -> figures/condunet_shades_{grid,poster}.png

Conditions: oracle (right shade), wrong_shade (right word, other shade), wrong (another word), none.
Control as in #34: the no-token output with its mean ab moved to the shade's centre. Like the
word, the right shade comes from the true colours, so oracle is a best case.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.stats import wilcoxon
from skimage.color import lab2rgb, rgb2lab

from axis_probe import load_lab
from condcolor import data
from condcolor.compare import bootstrap_ci, load
from condcolor.predict import token_keys
from condcolor.protocol import IMG_DIR, split_ids

RUN = "condunet_shades"
MODES = ["oracle", "wrong_shade", "wrong", "none"]


def derive():
    with open(data.CAST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["ab"] = np.array([float(r["a_mean"]), float(r["b_mean"])])
    for word in data.TOKENS:
        mine = [r for r in rows if r["token"] == word]
        x = np.array([r["ab"] for r in mine if r["split"] == "train"])
        fits = [kmeans2(x, 2, minit="++", seed=s) for s in range(20)]
        c = min((f[0] for f in fits), key=lambda c: (np.linalg.norm(x[:, None] - c[None], axis=2).min(1) ** 2).sum())
        c = c[c[:, 0].argsort()]
        for r in mine:
            r["shade"] = f"{word}_{('green', 'plain')[int(np.linalg.norm(r['ab'] - c, axis=1).argmin())]}"
    with open(data.SHADE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "a_mean", "b_mean", "token", "shade"])
        w.writerows([r[k] for k in ("id", "split", "a_mean", "b_mean", "token", "shade")] for r in rows)
    for s, c in zip(data.SHADES, centres()):
        n = [sum(r["shade"] == s and r["split"] == sp for r in rows) for sp in ("train", "val", "test")]
        print(f"{s:14s} centre a {c[0]:6.1f}  b {c[1]:6.1f}   train/val/test {n}")


def centres():
    with open(data.SHADE_CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    return [np.array([np.mean([float(r[k]) for r in rows if r["shade"] == s]) for k in ("a_mean", "b_mean")])
            for s in data.SHADES]


def shift_to_shade(ids):
    """dE_ab per image of the no-token output with its mean ab moved to the right shade's centre."""
    cen, out = centres(), {}
    for i, k in zip(ids, token_keys(ids, "oracle", names=data.SHADES)):
        gt, size = load_lab(IMG_DIR / f"{i}.jpg")
        pr, _ = load_lab(Path("outputs") / f"{RUN}_real_none" / f"{i}.png", size)
        pr[..., 0] = gt[..., 0]
        pr[..., 1:] += cen[k] - pr[..., 1:].reshape(-1, 2).mean(0)
        q = rgb2lab(np.clip(lab2rgb(pr), 0, 1))
        out[i] = float(np.sqrt(((q[..., 1:] - gt[..., 1:]) ** 2).sum(-1)).mean())
    return out


def evaluate():
    for m in MODES:
        subprocess.run([sys.executable, "-m", "condcolor.predict", f"checkpoints/{RUN}/best.pt", "--token", m], check=True)
        subprocess.run([sys.executable, "-m", "condcolor.protocol", f"outputs/{RUN}_real_{m}"], check=True)
    ids = split_ids("test")
    v = {m: load(f"{RUN}_real_{m}", "test") for m in MODES}
    v["shift_to_shade"] = shift_to_shade(ids)
    v["word"] = load("condunet_cast_real_oracle", "test")
    v["word_none"] = load("condunet_cast_real_none", "test")
    v["grey"] = load("grey_reference", "test")
    for k, d in v.items():
        print(f"{k:16s}{np.mean([d[i] for i in ids]):7.2f}")
    family = [("oracle", "word", "does the right shade beat the right word (#32)?"),
              ("oracle", "shift_to_shade", "is it more than a tint shift?"),
              ("oracle", "none", "what the shade buys"),
              ("wrong_shade", "none", "right word, wrong shade: still better than no hint?")]
    rows = []
    print(f"paired Wilcoxon, Bonferroni x{len(family)} (diff = B - A; positive = A better)")
    for a, b, q in family:
        d = np.array([v[b][i] - v[a][i] for i in ids])
        p = wilcoxon(d).pvalue
        lo, hi = bootstrap_ci(d)
        rows.append({"A": a, "B": b, "question": q, "n": len(ids),
                     "mean_A": round(float(np.mean([v[a][i] for i in ids])), 3),
                     "mean_B": round(float(np.mean([v[b][i] for i in ids])), 3),
                     "diff_B_minus_A": round(float(d.mean()), 3), "ci_lo": round(float(lo), 3),
                     "ci_hi": round(float(hi), 3), "A_better": int((d > 0).sum()),
                     "p_wilcoxon": float(f"{p:.4g}"), "p_bonferroni": float(f"{min(1, p * len(family)):.4g}")})
        print("  " + "  ".join(f"{k} {x}" for k, x in rows[-1].items() if k != "n"))
    with open(f"results/{RUN}_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def figure():
    """Rows by rule, not by eye: per shade the test photo with the median gain over the word,
    then the photo where the shade loses most to the word. The poster keeps the three green
    shades (the direction the words miss) and that failure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from condcolor.protocol import load_truth, recombine

    ids = split_ids("test")
    runs = {"right word": "condunet_cast_real_oracle", "right shade": f"{RUN}_real_oracle",
            "wrong shade": f"{RUN}_real_wrong_shade"}
    v = {k: load(r, "test") for k, r in runs.items()}
    grey = load("grey_reference", "test")
    shade = dict(zip(ids, token_keys(ids, "oracle", names=data.SHADES)))
    gain = {i: v["right word"][i] - v["right shade"][i] for i in ids}
    rows = []
    for k in range(len(data.SHADES)):
        mine = sorted((i for i in ids if shade[i] == k), key=gain.get)
        rows.append((mine[len(mine) // 2], data.SHADES[k].replace("_", ", ")))
    worst = min(ids, key=gain.get)
    rows.append((worst, "worst loss\n" + data.SHADES[shade[worst]].replace("_", ", ")))

    def draw(out, rows, height, fs):
        cols = ["grey input", *runs, "true colours"]
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(13, height * len(rows)))
        for r, (iid, name) in enumerate(rows):
            truth = load_truth(iid)
            L = rgb2lab(truth)[..., 0]
            ims = [lab2rgb(np.stack([L, 0 * L, 0 * L], axis=2))]
            for run in runs.values():
                pred = np.asarray(Image.open(f"outputs/{run}/{iid}.png").convert("RGB"), dtype=np.float32) / 255.0
                ims.append(recombine(truth, pred)[0])
            notes = [f"{grey[iid]:.1f}", *(f"{v[k][iid]:.1f}" for k in runs), ""]
            for c, (im, note) in enumerate(zip([*ims, truth], notes)):
                ax = axes[r, c]
                ax.imshow(im)
                ax.set_xticks([]), ax.set_yticks([])
                ax.spines[:].set_visible(False)
                ax.set_xlabel(f"$\\Delta E$ {note}" if note else "", fontsize=fs - 1, labelpad=2)
                if r == 0:
                    ax.set_title(cols[c], fontsize=fs + 1)
            axes[r, 0].set_ylabel(name, fontsize=fs)
            print(f"{iid}  {name!r:28}" + "  ".join(f"{k} {v[k][iid]:.2f}" for k in runs))
        fig.tight_layout(h_pad=0.6, w_pad=0.4)
        fig.savefig(f"figures/{RUN}_{out}.png", dpi=200 if out == "poster" else 130)

    for name, keep, h, fs in (("grid", rows, 2.15, 10), ("poster", [rows[0], rows[2], rows[4], rows[-1]], 2.45, 14)):
        draw(name, keep, h, fs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["derive", "evaluate", "figure"])
    {"derive": derive, "evaluate": evaluate, "figure": figure}[ap.parse_args().step]()
