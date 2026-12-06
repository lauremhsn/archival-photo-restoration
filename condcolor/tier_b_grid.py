"""Tier B showcase (#40): real greyscale scans, never seen in colour, coloured by the UNet.

Columns: greyscale scan | reflect (no token) | cool | neutral | warm  (the #32 model, token forced).
No ground truth, so this is qualitative only: no scores.

Two modes
  python -m condcolor.tier_b_grid --sheets            # contact sheets of every scan, for picking
  python -m condcolor.tier_b_grid --ids 2019... ...   # the poster figure for the chosen scans

Needs outputs/tier_b/{reflect_real,cast_real_cool,cast_real_neutral,cast_real_warm} from
predict.py --split tier_b. Sheets go to outputs/tier_b/sheets/ (not in git).
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from condcolor.predict import TIER_B_DIR, TIER_B_LIST

COLS = [("greyscale scan", None), ("reflect (no word)", "reflect_real"),
        ("cool", "cast_real_cool"), ("neutral", "cast_real_neutral"), ("warm", "cast_real_warm")]
OUT = Path("outputs/tier_b")


def row_images(iid, thumb=None):
    imgs = []
    for _, folder in COLS:
        f = TIER_B_DIR / f"{iid}.jpg" if folder is None else OUT / folder / f"{iid}.png"
        im = Image.open(f).convert("RGB")
        if folder is None:
            im = im.convert("L").convert("RGB")  # show the scan as the model saw it
        if thumb:
            im.thumbnail((thumb, thumb))
        imgs.append(np.asarray(im))
    return imgs


def draw(ids, path, titles, thumb=None, scale=2.4):
    fig, ax = plt.subplots(len(ids), len(COLS), figsize=(scale * len(COLS), scale * 0.85 * len(ids)),
                           squeeze=False)
    for r, iid in enumerate(ids):
        for c, img in enumerate(row_images(iid, thumb)):
            a = ax[r, c]
            a.imshow(img)
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if r == 0:
                a.set_title(COLS[c][0], fontsize=10)
        ax[r, 0].set_ylabel(f"{iid}\n{titles.get(iid, '')[:28]}", fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110 if thumb else 150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheets", action="store_true", help="contact sheets of every scan")
    ap.add_argument("--per-page", type=int, default=15)
    ap.add_argument("--ids", nargs="+", help="scans for the poster figure")
    ap.add_argument("--figure", default="figures/condunet_tier_b_showcase.png")
    args = ap.parse_args()

    with open(TIER_B_LIST, encoding="utf-8") as f:
        titles = {r["id"]: r["title"] for r in csv.DictReader(f)}
    ids = [i for i in titles if (OUT / "cast_real_warm" / f"{i}.png").exists()]

    if args.sheets:
        pages = [ids[k:k + args.per_page] for k in range(0, len(ids), args.per_page)]
        for n, page in enumerate(pages, 1):
            draw(page, OUT / "sheets" / f"sheet_{n:02d}.png", titles, thumb=320)
        print(f"wrote {len(pages)} sheets ({len(ids)} scans) to {OUT / 'sheets'}")
    if args.ids:
        draw(args.ids, Path(args.figure), titles)
        print(f"wrote {args.figure}")
    if not (args.sheets or args.ids):
        ap.error("give --sheets and/or --ids")


if __name__ == "__main__":
    main()
