"""Season / vegetation deriver with the cast removed (#33), go/no-go for a second token axis.

The raw green-pixel count (axis_probe.py) flags almost every photo, because this archive's
warm cast is itself yellow-green (hue ~122 deg, inside the 100-180 deg "green" band). Here each
pixel's ab is taken relative to its own image's mean ab before thresholding, so a global cast
no longer counts as plants.

Checked against the vegetation keywords from conditioning_audit.py (title + subject + notes).
Go/no-go (from the issue): under ~10 vegetated test images -> qualitative only, no token.

Writes results/season_deriver.csv (per image) and figures/season_deriver_check.png.

Usage
  python -m condcolor.season_deriver
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import color

from condcolor.protocol import IMG_DIR, SPLIT

CHROMA_FLOOR = 5.0           # same as axis_probe.py
GREEN_HUE = (100.0, 180.0)   # same as axis_probe.py
L_RANGE = (15.0, 85.0)       # ignore near-black borders and blown-out sky
# keyword list from conditioning_audit.py, matched as whole words (+ plural) so "Olivet",
# "Palmyra", "street" don't count; title + notes gives 67 hits, close to the 64 in the issue
VEG = re.compile(r"\b(?:oleander|flower|bloom|blossom|tree|palm|garden|grove|orchard|"
                 r"vine|grass|field|wheat|olive|cedar|fig|cactus|shrub|forest|crop)s?\b")
GO_MIN_TEST = 10


def green_fractions(path, size=256):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    lab = color.rgb2lab(np.asarray(im, dtype=np.float64) / 255.0)
    L, ab = lab[..., 0], lab[..., 1:]

    def frac(a, b):
        c = np.hypot(a, b)
        h = np.degrees(np.arctan2(b, a)) % 360
        g = (c >= CHROMA_FLOOR) & (h >= GREEN_HUE[0]) & (h < GREEN_HUE[1])
        return g

    raw = frac(ab[..., 0], ab[..., 1])
    rel_ab = ab - ab.reshape(-1, 2).mean(0)  # remove the image's own cast
    rel = frac(rel_ab[..., 0], rel_ab[..., 1]) & (L > L_RANGE[0]) & (L < L_RANGE[1])
    return float(raw.mean()), float(rel.mean()), rel, np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.05, 0.10, 0.15])
    args = ap.parse_args()

    with open(SPLIT, encoding="utf-8") as f:
        split = {r["id"]: r["split"] for r in csv.DictReader(f)}
    with open("matson.csv", encoding="utf-8") as f:
        meta = {r["id"]: r for r in csv.DictReader(f) if r["id"] in split}
    kw = {i: bool(VEG.search(" ".join(meta[i].get(k, "") for k in ("title", "subject", "notes")).lower()))
          for i in split}

    rows, masks = [], {}
    for n, i in enumerate(sorted(split), 1):
        raw, rel, mask, img = green_fractions(IMG_DIR / f"{i}.jpg")
        rows.append({"id": i, "split": split[i], "keyword_veg": int(kw[i]),
                     "green_raw": round(raw, 4), "green_cast_removed": round(rel, 4)})
        masks[i] = (img, mask)
        if n % 100 == 0:
            print(f"{n}/{len(split)}")

    out = Path("results/season_deriver.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nkeyword vegetation hits: {sum(kw.values())}/{len(kw)} "
          f"(test {sum(kw[i] for i in split if split[i] == 'test')})")
    print(f"\n{'measure':<22}{'thr':>5}{'train':>7}{'val':>5}{'test':>6}   vs keywords: precision recall")
    for col in ("green_raw", "green_cast_removed"):
        for t in args.thresholds:
            flag = {r["id"]: r[col] > t for r in rows}
            cnt = {s: sum(flag[i] for i in split if split[i] == s) for s in ("train", "val", "test")}
            tp = sum(flag[i] and kw[i] for i in split)
            prec = tp / max(1, sum(flag.values()))
            rec = tp / max(1, sum(kw.values()))
            print(f"{col:<22}{t:5.2f}{cnt['train']:7d}{cnt['val']:5d}{cnt['test']:6d}   {prec:9.2f} {rec:6.2f}")

    # go/no-go on the cast-removed measure at the middle threshold
    t = args.thresholds[len(args.thresholds) // 2]
    test_flag = [r for r in rows if r["split"] == "test" and r["green_cast_removed"] > t]
    both = [r for r in test_flag if r["keyword_veg"]]
    flagged = [r for r in rows if r["green_cast_removed"] > t]
    prec = sum(r["keyword_veg"] for r in flagged) / max(1, len(flagged))
    chance = sum(kw.values()) / len(kw)
    kw_test = sum(kw[i] for i in split if split[i] == "test")
    # a usable label needs enough test images AND to find vegetation better than picking at random
    valid = prec > 1.5 * chance
    verdict = "GO" if (valid and len(test_flag) >= GO_MIN_TEST) else "NO-GO (qualitative only)"
    print(f"\ngo/no-go at cast-removed > {t:.2f}: {len(test_flag)} flagged test images "
          f"({len(both)} keyword-confirmed); precision {prec:.2f} vs chance {chance:.2f} "
          f"({'better' if valid else 'no better'} than random); keyword-only labels: {kw_test} test images "
          f"-> {verdict}")

    # visual check: top 8 by the cast-removed measure, and 4 keyword hits it scores lowest
    top = sorted(rows, key=lambda r: -r["green_cast_removed"])[:8]
    missed = sorted([r for r in rows if r["keyword_veg"]], key=lambda r: r["green_cast_removed"])[:4]
    pick = top + missed  # 12 images: 2 blocks of 6 columns, photo row + overlay row each
    fig, ax = plt.subplots(4, 6, figsize=(15, 10))
    for k, r in enumerate(pick):
        img, mask = masks[r["id"]]
        over = img.copy()
        over[mask] = (0.4 * over[mask] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
        block, cc = divmod(k, 6)
        for j, pic in enumerate((img, over)):
            a = ax[block * 2 + j, cc]
            a.imshow(pic)
            a.set_xticks([])
            a.set_yticks([])
            if j == 0:
                tag = "top" if k < 8 else "keyword, low score"
                a.set_title(f"{r['id']} ({tag})\ncast-removed {100 * r['green_cast_removed']:.0f}%, "
                            f"raw {100 * r['green_raw']:.0f}%", fontsize=7)
    fig.suptitle("Season deriver check: magenta = pixels counted as vegetation after removing the cast",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/season_deriver_check.png", dpi=110)
    print(f"wrote {out} and figures/season_deriver_check.png")


if __name__ == "__main__":
    main()
