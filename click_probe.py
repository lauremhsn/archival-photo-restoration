"""does a click do anything? same photo, same spot, different click colours. also how much of the click survives model1-4."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from condcolor import data
from finetune_click import build, hints, pick, pooled, quantise, run
from finetune_sig17 import HW, prep, set_mode
from bits import kmeans

COLOURS = {"pink": (45.0, 0.0), "yellow": (0.0, 60.0), "blue": (0.0, -45.0), "green": (-40.0, 30.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sig17ft_cast/best.pt", help="or 'pretrained'")
    ap.add_argument("--mask", action="store_true")
    ap.add_argument("--id", default="2019705860")
    ap.add_argument("--yx", nargs=2, type=int, help="click spot at 256px, default = most distinctive spot")
    ap.add_argument("--glob", default="k64", choices=["none", "k64", "exact"])
    ap.add_argument("--patch", type=int, default=9)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build("pretrained" if a.mask else a.ckpt, a.mask, False, dev)
    if a.mask and a.ckpt != "pretrained":
        net.load_state_dict(torch.load(a.ckpt, map_location=dev))
    set_mode(net, False)

    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    mean = {r["id"]: np.array([float(r["a_mean"]), float(r["b_mean"])]) for r in rows}
    book = kmeans(np.array([mean[r["id"]] for r in rows if r["split"] == "train"]), 64)
    g = None if a.glob == "none" else (mean[a.id] if a.glob == "exact" else quantise(mean[a.id], book))

    l_orig, l_rs, ab = prep(a.id)
    l1, ab1 = l_rs[None].to(dev), ab[None].to(dev)
    if a.yx:
        y, x = a.yx
    else:
        y, x = pick(pooled(torch.sqrt(((ab - torch.as_tensor(mean[a.id], dtype=torch.float32)[:, None, None]) ** 2).sum(0))), [], a.patch)
    true_c = ab[:, y:y + a.patch, x:x + a.patch].mean((1, 2)).numpy()
    print(f"{a.id}, click at y={y} x={x} ({a.patch}px), true colour there a={true_c[0]:.1f} b={true_c[1]:.1f}, global {a.glob}")

    feats = {}
    hooks = [getattr(net, f"model{k}").register_forward_hook(lambda m, i, o, k=k: feats.__setitem__(k, o.detach())) for k in (1, 2, 3, 4)]
    tiles = []
    with torch.no_grad():
        h, m, lm = hints(1, [g], [[]], a.patch, dev)
        p0 = run(net, l1, h, m, lm)
        f0 = dict(feats)
        tiles.append(p0)
        cy, cx = y + a.patch // 2, x + a.patch // 2
        yy, xx = np.mgrid[0:HW, 0:HW]
        dist = np.hypot(yy - cy, xx - cx)
        rings = {"<=8": dist <= 8, "8-16": (dist > 8) & (dist <= 16), "16-32": (dist > 16) & (dist <= 32), ">32": dist > 32}
        for ps in (3, 9):
            py, px = cy - ps // 2, cx - ps // 2
            print(f"-- {ps}x{ps} click")
            for name, c in [("true", true_c)] + list(COLOURS.items()):
                c = np.array(c, dtype=np.float32)
                h, m, lm = hints(1, [g], [[(py, px, c)]], ps, dev)
                p = run(net, l1, h, m, lm)
                if ps == a.patch:
                    tiles.append(p)
                d = torch.sqrt(((p - p0) ** 2).sum(1))[0].cpu().numpy()
                at = p[0, :, py:py + ps, px:px + ps].mean((1, 2)).cpu().numpy()
                print(f"{name}: off by {np.linalg.norm(at - c):.1f} at click (no click {np.linalg.norm(p0[0, :, py:py + ps, px:px + ps].mean((1, 2)).cpu().numpy() - c):.1f})"
                      f" | change " + " ".join(f"{k} {d[v].mean():.2f}" for k, v in rings.items())
                      + f" | {100 * (d > 2).mean():.2f}% px moved >2"
                      + " | features " + " ".join(f"m{k} {((feats[k] - f0[k]).norm() / f0[k].norm()).item():.4f}" for k in (1, 2, 3, 4)))
    for hk in hooks:
        hk.remove()

    import baseline as b
    out = Path("outputs/probe")
    out.mkdir(parents=True, exist_ok=True)
    ims = [np.clip(b.colorizers.postprocess_tens(l_rs[None], t.cpu()), 0, 1) for t in tiles]
    for im in ims:
        im[y:y + a.patch, x:x + 1] = im[y:y + a.patch, x + a.patch - 1:x + a.patch] = (1, 0, 0)
        im[y:y + 1, x:x + a.patch] = im[y + a.patch - 1:y + a.patch, x:x + a.patch] = (1, 0, 0)
    strip = (np.concatenate(ims, 1) * 255).round().astype(np.uint8)
    tag = "pre" if a.ckpt == "pretrained" else Path(a.ckpt).parent.name
    p = out / f"{a.id}_{tag}_{a.glob}.png"
    Image.fromarray(strip).save(p)
    print(f"wrote {p} (no click, true, {', '.join(COLOURS)}; red box = click)")


if __name__ == "__main__":
    main()
