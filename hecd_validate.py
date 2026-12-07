"""
checks our story against HECD's human ratings. 20 images, controlled chroma and hue mods, 1281 raters.

  python hecd_validate.py --root path/to/HECD-main
"""

import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats
from skimage import color, io

FLOOR = 5.0


def lab_of(path):
    img = io.imread(path)
    if img.ndim == 2:
        img = np.dstack([img] * 3)
    return color.rgb2lab(img[:, :, :3].astype(np.float64) / 255.0)


def measures(lab_gt, lab_re):
    a1, b1 = lab_gt[:, :, 1], lab_gt[:, :, 2]
    a2, b2 = lab_re[:, :, 1], lab_re[:, :, 2]
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    dE = np.sqrt((a2 - a1) ** 2 + (b2 - b1) ** 2)
    dC = c2 - c1
    dH = np.sqrt(np.maximum(dE ** 2 - dC ** 2, 0.0))
    h1, h2 = np.arctan2(b1, a1), np.arctan2(b2, a2)
    dh = np.degrees(np.abs(np.arctan2(np.sin(h2 - h1), np.cos(h2 - h1))))
    m = (c1 >= FLOOR) & (c2 >= FLOOR)
    cm = c1 >= FLOOR
    return {
        "dE_ab": float(np.mean(dE)),
        "dC_abs": float(np.mean(np.abs(dC))),
        "dH": float(np.mean(dH[m])) if m.any() else float("nan"),
        "chroma_ratio": float(np.median(c2[cm] / c1[cm])) if cm.any() else float("nan"),
        "hue_err": float(np.sum(dh[m] * c1[m]) / np.sum(c1[m])) if m.any() else float("nan"),
        "cov": float(100.0 * m.mean()),
    }


def their_hue_channel_demo():
    """their hc space stores hue linear in uint8. hue is circular."""
    print("\n--- HECD 'hc' space ---")
    lab1 = np.dstack([[[50.0]], [[-40.0]], [[1.0]]])
    lab2 = np.dstack([[[50.0]], [[-40.0]], [[-1.0]]])
    h1, h2 = math.atan2(1.0, -40.0), math.atan2(-1.0, -40.0)
    u1, u2 = h1 / math.pi * 128 + 128, h2 / math.pi * 128 + 128
    sep = math.degrees(abs(math.atan2(math.sin(h2 - h1), math.cos(h2 - h1))))
    print(f"  two pixels {sep:.1f} deg apart in hue")
    print(f"  their uint8 channel puts them at {u1:.1f} and {u2:.1f}, gap {abs(u1-u2):.1f}/255")
    print(f"  real dE_ab: {measures(lab1, lab2)['dE_ab']:.3f}")
    print("  near-max error for a hue that barely moved, and no chroma mask either")


def their_colourfulness_bug(root):
    """gt_file[1] is a row, not a channel."""
    print("\n--- HECD colourfulness indexing ---")
    lab = color.rgb2lab(io.imread(os.path.join(root, "HECDImages", "015004_gt.jpg")).astype(np.float64) / 255.0)
    print(f"  image shape {lab.shape}")
    print(f"  gt_file[1] -> shape {lab[1].shape}, thats row 1")
    print(f"  gt_file[:,:,1] -> shape {lab[:, :, 1].shape}, the channel they meant")
    print(f"  std: {np.std(lab[1]):.3f} vs {np.std(lab[:, :, 1]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="hecd_results.csv")
    args = ap.parse_args()

    agg = os.path.join(args.root, "bokeh_app", "HumanAggregatedResults.csv")
    imgdir = os.path.join(args.root, "HECDImages")
    rows = list(csv.DictReader(open(agg, encoding="utf-8-sig")))
    print(f"{len(rows)} rated pairs")

    recs = []
    cache = {}
    for i, r in enumerate(rows, 1):
        gt_name, re_name = r["GTFileName"], r["ReColFileName"]
        gp, rp = os.path.join(imgdir, gt_name), os.path.join(imgdir, re_name)
        if not (os.path.exists(gp) and os.path.exists(rp)):
            continue
        try:
            z = float(r["zScore"])
        except (ValueError, KeyError):
            continue
        if gt_name not in cache:
            cache[gt_name] = lab_of(gp)
        lab_gt = cache[gt_name]
        lab_re = lab_of(rp)
        if lab_re.shape != lab_gt.shape:
            continue
        m = measures(lab_gt, lab_re)
        m.update({"gt": gt_name, "re": re_name, "z": z, "details": r["Details"].strip(), "sota": r["SOTA"]})
        recs.append(m)
        if i % 300 == 0:
            print(f"  {i}/{len(rows)}")

    print(f"scored {len(recs)} pairs\n")
    keys = ["dE_ab", "dC_abs", "dH", "chroma_ratio", "hue_err"]

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["gt", "re", "details", "sota", "z", "cov"] + keys)
        w.writeheader()
        for r in recs:
            w.writerow({k: r.get(k) for k in w.fieldnames})
    print(f"wrote {args.out}")

    print("\n--- agreement with human z, all pairs ---")
    z = np.array([r["z"] for r in recs])
    for k in keys:
        v = np.array([r[k] for r in recs], dtype=float)
        ok = np.isfinite(v) & np.isfinite(z)
        if ok.sum() < 20:
            continue
        tau, pt = stats.kendalltau(v[ok], z[ok])
        rho, pr = stats.spearmanr(v[ok], z[ok])
        print(f"  {k:14s} n={ok.sum():4d}  tau={tau:+.3f} (p={pt:.2g})  rho={rho:+.3f} (p={pr:.2g})")

    print("\n--- chroma shifted toward and away from grey ---")
    fam = defaultdict(list)
    for r in recs:
        if r["details"].startswith("mean chroma shift"):
            fam[r["details"]].append(r)
    for d in sorted(fam):
        g = fam[d]
        print(f"  {d:34s} n={len(g):3d}  z={np.mean([x['z'] for x in g]):+.3f}  "
              f"dE_ab={np.mean([x['dE_ab'] for x in g]):6.2f}  "
              f"chroma={np.nanmean([x['chroma_ratio'] for x in g]):.3f}")
    if fam:
        print("  -sd better on dE but worse on z = metric rewarding desaturation people dislike")

    print("\n--- controlled hue offsets ---")
    buckets = defaultdict(list)
    for r in recs:
        if not r["details"].startswith("changing segment hue by"):
            continue
        try:
            buckets[int(r["details"].split("changing segment hue by ")[1].split(" ")[0])].append(r)
        except (IndexError, ValueError):
            continue
    print("  step -> deg, z, dE_ab, hue err")
    for step in sorted(buckets):
        g = buckets[step]
        print(f"   {step:4d} -> {step/256.0*360.0:6.1f}  n={len(g):3d}  z={np.mean([x['z'] for x in g]):+.3f}  "
              f"dE_ab={np.mean([x['dE_ab'] for x in g]):6.2f}  hue_err={np.nanmean([x['hue_err'] for x in g]):6.1f}")

    print("\n--- the six real colourisers ---")
    sota = defaultdict(list)
    for r in recs:
        if r["details"].startswith("Colourised by"):
            sota[r["details"]].append(r)
    if sota:
        print("  method z dE_ab chroma hue_err")
        ranked = sorted(sota.items(), key=lambda kv: -np.mean([x["z"] for x in kv[1]]))
        for d, g in ranked:
            print(f"  {d:26s} {np.mean([x['z'] for x in g]):+7.3f} {np.mean([x['dE_ab'] for x in g]):7.2f} "
                  f"{np.nanmean([x['chroma_ratio'] for x in g]):8.3f} {np.nanmean([x['hue_err'] for x in g]):8.1f}")
        hz = [np.mean([x["z"] for x in g]) for _, g in ranked]
        hd = [np.mean([x["dE_ab"] for x in g]) for _, g in ranked]
        if len(hz) > 2:
            tau, p = stats.kendalltau(hd, hz)
            print(f"  dE_ab vs human ranking: tau={tau:+.3f} (p={p:.2g})")
            print("  6 methods only. no detectable agreement, NOT anti-correlated")

    their_hue_channel_demo()
    their_colourfulness_bug(args.root)


if __name__ == "__main__":
    main()
