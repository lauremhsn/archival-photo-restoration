"""showcase one photo: grey | automatic | picked cast | cast + residual | + your region fixes.
works on a test id (scores it) or any grey image (tier b, no score). --grid first to see the 64 casts."""
import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, gaussian_filter, label, sobel
from skimage import color

import baseline as b
from bits import kmeans
from condcolor import data
from condcolor.protocol import load_truth
from finetune_cast import hints as cast_hints
from finetune_sig17 import set_mode
from fusion_net import Net
from local_pick import regions
from region_edit2 import FRAC, guided, neighbours
from region_edit3 import edge_strength, spread

NAMED = {"sand": (5, 25), "warmsand": (9, 32), "brown": (15, 25), "terracotta": (30, 30), "pink": (45, 5), "red": (55, 35),
         "green": (-30, 30), "olive": (-10, 30), "sky": (-10, -30), "sea": (-15, -20), "stone": (3, 12), "skin": (15, 20),
         "white": (0, 0)}


def colour(s):
    if s in NAMED:
        return np.array(NAMED[s], float)
    a_, b_ = s.split(",")
    return np.array([float(a_), float(b_)])


def wand(L, x, y, tol, r=12):
    """pixels of similar brightness connected to (x, y), not crossing strong edges"""
    H, W = L.shape
    Ls = gaussian_filter(L, 2)
    edge = binary_dilation(np.hypot(sobel(Ls, 0), sobel(Ls, 1)) / 8 > 1.5)
    yi, xi = min(int(y * H), H - 1), min(int(x * W), W - 1)
    y0, y1, x0, x1 = max(0, yi - r), min(H, yi + r + 1), max(0, xi - r), min(W, xi + r + 1)
    ok = ~edge[y0:y1, x0:x1]
    if ok.any():  # move a seed sitting on an edge to the nearest similar non-edge pixel
        gy, gx = np.mgrid[y0 - yi:y1 - yi, x0 - xi:x1 - xi]
        d = np.where(ok, np.abs(Ls[y0:y1, x0:x1] - Ls[yi, xi]) + 0.05 * np.hypot(gy, gx), np.inf)
        k = np.unravel_index(d.argmin(), d.shape)
        yi, xi = y0 + k[0], x0 + k[1]
        lab, _ = label((np.abs(Ls - Ls[yi, xi]) < tol) & ~edge)
    else:
        lab, _ = label(np.abs(Ls - Ls[yi, xi]) < tol)
    return binary_fill_holes(binary_closing(lab == lab[yi, xi], iterations=3))


def render(net, rgb8, hint_fn, dev):
    l_orig, l_rs = b.colorizers.preprocess_img(rgb8, HW=(256, 256))
    h, m = hint_fn()
    with torch.no_grad():
        pred = net(l_rs.to(dev), h.to(dev), m.to(dev)).cpu()
    return np.clip(b.colorizers.postprocess_tens(l_orig, pred), 0, 1)


def ab_at(rgb, hw):
    im = Image.fromarray((rgb * 255).round().astype(np.uint8))
    if im.size != (hw[1], hw[0]):
        im = im.resize((hw[1], hw[0]), Image.BICUBIC)
    return color.rgb2lab(np.asarray(im, dtype=np.float32) / 255)[..., 1:]


def to_rgb(L, ab):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.clip(color.lab2rgb(np.concatenate([L[..., None], ab], 2)), 0, 1)


def de(ab, gt):
    return float(np.sqrt(((ab - gt) ** 2).sum(-1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="a photo id from the archive (scored)")
    ap.add_argument("--image", help="any grey image path (tier b, not scored)")
    ap.add_argument("--grid", action="store_true", help="just save the 64 cast options and stop")
    ap.add_argument("--cast", default="none", help="cast index 0-63 from the grid, or none")
    ap.add_argument("--base", help="use an existing output folder as cast + residual instead (test ids only)")
    ap.add_argument("--fix", nargs="*", default=[], help='x,y:colour or x,y:colour@tol (magic wand), x,y as 0-1 fractions, colour a name or "a,b"')
    ap.add_argument("--hops", type=int, default=1)
    ap.add_argument("--regions", default="slic", choices=["slic", "sam"], help="sam needs sam_view.py (tier b) or region_edit4.py (ids) run first")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--name", help="output name, default from id or image")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path("outputs/showcase")
    out.mkdir(parents=True, exist_ok=True)

    truth = None
    if a.id:
        truth = load_truth(a.id)
        rgb = truth
    else:
        rgb = np.asarray(Image.open(a.image).convert("RGB"), dtype=np.float32) / 255
    im = Image.fromarray((rgb * 255).round().astype(np.uint8))
    if max(im.size) > a.side:
        im.thumbnail((a.side, a.side), Image.LANCZOS)
    small = np.asarray(im, dtype=np.float32) / 255
    L = color.rgb2lab(small)[..., 0]
    gt = color.rgb2lab(small)[..., 1:] if truth is not None else None
    grey8 = (np.repeat(color.lab2rgb(np.stack([L, np.zeros_like(L), np.zeros_like(L)], -1))[..., :1], 3, -1) * 255).round().astype(np.uint8)
    name = a.name or a.id or Path(a.image).stem

    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    book = kmeans(np.array([[float(r["a_mean"]), float(r["b_mean"])] for r in rows if r["split"] == "train"]), 64)
    cast_net = b.colorizers.siggraph17(pretrained=True).to(dev)
    cast_net.load_state_dict(torch.load("checkpoints/sig17ft_cast/best.pt", map_location=dev))
    set_mode(cast_net, False)

    if a.grid:
        tiles = []
        for i, c in enumerate(book):
            t = Image.fromarray((render(cast_net, grey8, lambda c=c: cast_hints([c]), dev) * 255).round().astype(np.uint8))
            t.thumbnail((200, 200))
            ImageDraw.Draw(t).text((4, 2), str(i), fill="white")
            tiles.append(t)
        w, h = tiles[0].size
        sheet = Image.new("RGB", (8 * w, 8 * h), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 8) * w, (i // 8) * h))
        sheet.save(out / f"{name}_casts.jpg", quality=92)
        print(f"wrote {out / f'{name}_casts.jpg'}, pick one with --cast N")
        return

    auto_net = b.colorizers.siggraph17(pretrained=True).to(dev)
    auto_net.load_state_dict(torch.load("checkpoints/sig17ft/best.pt", map_location=dev))
    set_mode(auto_net, False)
    hw = L.shape
    auto = ab_at(render(auto_net, grey8, lambda: cast_hints([None]), dev), hw)
    g = None if a.cast == "none" else book[int(a.cast)]
    cast = ab_at(render(cast_net, grey8, lambda: cast_hints([g]), dev), hw)

    if a.base:
        res = ab_at(np.asarray(Image.open(f"outputs/{a.base}/{a.id}.png").convert("RGB"), dtype=np.float32) / 255, hw)
    else:
        rnet = Net(True).to(dev)
        rnet.load_state_dict(torch.load("checkpoints/fusenet_res_nodonor_long/best.pt", map_location=dev))
        rnet.eval()
        t = lambda x: F.interpolate(torch.from_numpy(np.ascontiguousarray(np.atleast_3d(x).transpose(2, 0, 1))).float()[None], size=(256, 256), mode="area").to(dev)
        with torch.no_grad():
            _, r = rnet(t(L), t(cast), t(cast))
        res = cast + F.interpolate(r, size=hw, mode="bilinear")[0].permute(1, 2, 0).cpu().numpy()

    cur = res.astype(np.float64)
    if a.fix:
        if a.regions == "sam":
            f = Path(f"cache/sam/{a.id}_{a.side}.npy" if a.id else f"cache/sam/tierb_{name}_{a.side}.npy")
            if not f.exists():
                raise SystemExit(f"no sam regions at {f}, run sam_view.py on the image first")
            seg = np.load(f).astype(int)
            if seg.shape != L.shape:
                raise SystemExit(f"sam regions are {seg.shape}, photo is {L.shape}, rerun sam_view.py")
        else:
            seg = regions(L, 64)
        nseg = seg.max() + 1
        size = np.maximum(np.bincount(seg.ravel(), minlength=nseg), 1)
        mL = np.bincount(seg.ravel(), L.ravel(), nseg) / size
        mab = np.stack([np.bincount(seg.ravel(), res[..., c].ravel(), nseg) for c in (0, 1)], 1) / size[:, None]
        nb, es = neighbours(seg, nseg), edge_strength(seg, L, nseg)
        I, Fd, done = (L / 100).astype(np.float64), np.zeros_like(cur), []
        for f in a.fix:
            p, c = f.split(":")
            c, tol = (c.split("@") + [None])[:2]
            x, y = (float(v) for v in p.split(","))
            want = colour(c)
            if tol:  # magic wand, no spreading
                m = wand(L, x, y, float(tol))
                mu = cur[m].mean(0)
                Fd[m] += (want - mu) + (a.gamma - 1) * (cur[m] - mu)
            else:
                j = int(seg[min(int(y * hw[0]), hw[0] - 1), min(int(x * hw[1]), hw[1] - 1)])
                done.append(j)
                m = seg == j
                mu = cur[m].mean(0)
                Fd[m] += (want - mu) + (a.gamma - 1) * (cur[m] - mu)
                for i, s in spread(j, a.hops, done, nb, mL, mab, es, nseg).items():
                    Fd[seg == i] += s * (want - mu)
            cur = res + np.stack([guided(I, Fd[..., ch], 24, 2.5e-3) for ch in (0, 1)], -1)
            print(f"fix {f}: {100 * m.mean():.1f}% of the photo")

    panels = [("grey", np.repeat(L[..., None] / 100, 3, -1)), ("automatic", to_rgb(L, auto)), (f"cast {a.cast}", to_rgb(L, cast)),
              ("cast + residual", to_rgb(L, res))]
    if a.fix:
        panels.append((f"+ {len(a.fix)} fixes", to_rgb(L, cur)))
    if truth is not None:
        panels.append(("colour original", small))
        for (lab_, _), ab in zip(panels[1:], [auto, cast, res] + ([cur] if a.fix else [])):
            print(f"{lab_}: dE_ab {de(ab, gt):.2f} (at {max(hw)}px)")
    H = 360
    ims = [Image.fromarray((p * 255).round().astype(np.uint8)).resize((round(hw[1] * H / hw[0]), H), Image.LANCZOS) for _, p in panels]
    sheet = Image.new("RGB", (sum(i.width for i in ims) + 8 * (len(ims) - 1), H + 20), "white")
    x = 0
    for (t, _), i in zip(panels, ims):
        sheet.paste(i, (x, 20))
        ImageDraw.Draw(sheet).text((x + 2, 3), t, fill="black")
        x += i.width + 8
    sheet.save(out / f"{name}_panel.jpg", quality=92)
    Image.fromarray((to_rgb(L, cur) * 255).round().astype(np.uint8)).save(out / f"{name}_final.png")
    g_im = Image.fromarray((to_rgb(L, res) * 255).round().astype(np.uint8))
    d = ImageDraw.Draw(g_im)
    for k in range(1, 10):
        d.line([(k * hw[1] / 10, 0), (k * hw[1] / 10, hw[0])], fill="white")
        d.line([(0, k * hw[0] / 10), (hw[1], k * hw[0] / 10)], fill="white")
        d.text((k * hw[1] / 10 + 2, 2), f"{k / 10:.1f}", fill="white")
        d.text((2, k * hw[0] / 10 + 2), f"{k / 10:.1f}", fill="white")
    g_im.save(out / f"{name}_where.jpg", quality=90)
    with open(out / f"{name}_fixes.txt", "w", encoding="utf-8") as fh:
        fh.write(f"cast {a.cast}, regions {a.regions}, hops {a.hops}, gamma {a.gamma}\n" + "\n".join(a.fix) + "\n")
    print(f"wrote {out / f'{name}_panel.jpg'}, {name}_final.png, {name}_where.jpg (grid to read x,y), {name}_fixes.txt")


if __name__ == "__main__":
    main()
