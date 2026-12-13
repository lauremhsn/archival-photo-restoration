"""contact sheets: grey, original, then each model folder, rows spread from best to worst."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage import color

from condcolor.protocol import load_truth, recombine, split_ids

H = 180
PAD = 18


def de_table(name):
    p = Path(f"results/{name}_test.csv")
    if not p.exists():
        return {}
    return {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(p, encoding="utf-8"))}


def to_img(rgb):
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return im.resize((round(im.width * H / im.height), H), Image.BICUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="names under outputs/, first one sets the row order")
    ap.add_argument("--n", type=int, default=16, help="photos, spread over the ranking")
    ap.add_argument("--ids", nargs="*", help="pick photos yourself instead")
    ap.add_argument("--rows", type=int, default=8, help="rows per sheet")
    a = ap.parse_args()

    for f in a.folders:
        if not Path(f"outputs/{f}").is_dir():
            raise SystemExit(f"no outputs/{f}")
    des = {f: de_table(f) for f in a.folders}
    ids = split_ids("test")
    if a.ids:
        ids = a.ids
    else:
        first = des[a.folders[0]]
        if first:
            ids = sorted(ids, key=lambda i: first[i])
        ids = [ids[round(j)] for j in np.linspace(0, len(ids) - 1, min(a.n, len(ids)))]

    out = Path("outputs/contact")
    out.mkdir(parents=True, exist_ok=True)
    heads = ["grey", "original"] + a.folders
    for s in range(0, len(ids), a.rows):
        rows = []
        for i in ids[s:s + a.rows]:
            truth = load_truth(i)
            lab = color.rgb2lab(truth)
            lab[..., 1:] = 0
            cells = [(to_img(color.lab2rgb(lab)), i), (to_img(truth), "")]
            for f in a.folders:
                pred = np.asarray(Image.open(f"outputs/{f}/{i}.png").convert("RGB"), dtype=np.float32) / 255
                d = des[f].get(i)
                cells.append((to_img(recombine(truth, pred)[0]), f"dE {d:.1f}" if d is not None else ""))
            rows.append(cells)
        w = max(c[0].width for r in rows for c in r) + 10
        sheet = Image.new("RGB", (w * len(heads), PAD + len(rows) * (H + PAD)), "white")
        dr = ImageDraw.Draw(sheet)
        for k, h in enumerate(heads):
            dr.text((k * w + 4, 3), h, fill="black")
        for r, cells in enumerate(rows):
            y = PAD + r * (H + PAD)
            for k, (im, txt) in enumerate(cells):
                sheet.paste(im, (k * w + (w - im.width) // 2, y))
                dr.text((k * w + 4, y + H + 3), txt, fill="black")
        p = out / f"contact_{s // a.rows + 1:02d}.jpg"
        sheet.save(p, quality=92)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
