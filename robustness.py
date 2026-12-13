"""
Robustness sweep: colorization accuracy against input degradation severity.

Uses the 34 autochromes as ground truth. For each degradation type and severity
level, degrade the autochrome, colorize it, and measure chroma error against the
true colour original.

python robustness.py
python robustness.py --types fade noise blur --levels 0 0.5 1.0

--model ours: our four pipelines (automatic, + residual, k64 cast, cast + residual) on the
test split instead, 512px, plus a clean run. writes results/robust_pipeline_test.csv.
"""

import argparse
import csv
import os
import sys
import time
import warnings
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from skimage import color as skcolor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "colorization"))
sys.path.insert(0, os.path.join(HERE, "scripts"))

import colorizers  # noqa: E402
from degrade import CORE, EXTRA, degrade, image_seed  # noqa: E402

IMG_DIR = "data/matson/images"
FIG_DIR = "figures"
CSV = "matson.csv"


def load_meta():
    with open(CSV, encoding="utf-8") as fh:
        return {r["id"]: r for r in csv.DictReader(fh)}


def colourfulness(rgb):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                 + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def delta_e_ab(a, b):
    la = skcolor.rgb2lab(a)[:, :, 1:]
    lb = skcolor.rgb2lab(b)[:, :, 1:]
    return float(np.sqrt(((la - lb) ** 2).sum(axis=2)).mean())


def colorize(net, rgb_img, device):
    tens_l_orig, tens_l_rs = colorizers.preprocess_img(rgb_img, HW=(256, 256))
    tens_l_rs = tens_l_rs.to(device)
    with torch.no_grad():
        out = colorizers.postprocess_tens(tens_l_orig, net(tens_l_rs).cpu())
    return np.clip(out, 0, 1)


OURS = ["automatic", "automatic + residual", "cast (k64)", "cast + residual"]
OURS_COLS = ["#f47230", "#f2a600", "#257de0", "#00b894"]


def ours(args):
    """same damage, our pipeline, test split only"""
    import torch.nn.functional as F
    from scipy.stats import wilcoxon

    from bits import kmeans
    from condcolor import data
    from condcolor.protocol import load_truth, split_ids
    from finetune_cast import hints
    from finetune_sig17 import set_mode
    from fusion_net import Net

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def sig17(ck):
        net = colorizers.siggraph17(pretrained=True).to(dev)
        net.load_state_dict(torch.load(ck, map_location=dev))
        set_mode(net, False)
        return net

    def resnet(ck):
        net = Net(True).to(dev)
        net.load_state_dict(torch.load(ck, map_location=dev))
        return net.eval()

    @torch.no_grad()
    def render(net, u8, c):
        l_orig, l_rs = colorizers.preprocess_img(u8, HW=(256, 256))
        h, m = hints([c])
        rgb = np.clip(colorizers.postprocess_tens(l_orig, net(l_rs.to(dev), h.to(dev), m.to(dev)).cpu()), 0, 1)
        return skcolor.rgb2lab(rgb)[..., 1:]

    @torch.no_grad()
    def residual(net, L, ab):
        t = lambda x: F.interpolate(torch.from_numpy(np.ascontiguousarray(np.atleast_3d(x).transpose(2, 0, 1))).float()[None],
                                    size=(256, 256), mode="area").to(dev)
        _, r = net(t(L), t(ab), t(ab))
        return ab + F.interpolate(r, size=L.shape, mode="bilinear")[0].permute(1, 2, 0).cpu().numpy()

    def score(lab_t, ab):  # protocol style: truth L + our ab, gamut clip
        rgb = np.clip(skcolor.lab2rgb(np.concatenate([lab_t[..., :1], ab], 2)), 0, 1)
        return float(np.sqrt(((skcolor.rgb2lab(rgb)[..., 1:] - lab_t[..., 1:]) ** 2).sum(-1)).mean())

    auto, cast = sig17("checkpoints/sig17ft/best.pt"), sig17("checkpoints/sig17ft_cast/best.pt")
    r_auto, r_cast = resnet("checkpoints/fusenet_res_nodonor_auto/best.pt"), resnet("checkpoints/fusenet_res_nodonor_long/best.pt")
    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    mean = {r["id"]: np.array([float(r["a_mean"]), float(r["b_mean"])]) for r in rows}
    book = kmeans(np.array([mean[r["id"]] for r in rows if r["split"] == "train"]), 64)
    ids = split_ids("test")[: args.limit or None]
    conds = [("clean", 0.0)] + [(t, s) for t in args.types for s in args.levels]
    print(f"{len(ids)} test photos x {len(conds)} conditions x 4 pipelines, on {dev}")

    out, t0 = [], time.time()
    for k, iid in enumerate(ids, 1):
        im = Image.fromarray((load_truth(iid) * 255).round().astype(np.uint8))
        im.thumbnail((args.side, args.side), Image.LANCZOS)
        u8 = np.asarray(im)
        lab_t = skcolor.rgb2lab(u8 / 255.0)
        c = book[((book - mean[iid]) ** 2).sum(1).argmin()]  # the person answers from the clean photo
        for typ, sev in conds:
            x = u8 if typ == "clean" else degrade(u8, image_seed(args.seed, iid), [typ], sev)[0]
            L = skcolor.rgb2lab(x / 255.0)[..., 0]
            p_auto, p_cast = render(auto, x, None), render(cast, x, c)
            for m, p in zip(OURS, [p_auto, residual(r_auto, L, p_auto), p_cast, residual(r_cast, L, p_cast)]):
                out.append({"id": iid, "type": typ, "severity": sev, "model": m, "delta_e_ab": score(lab_t, p)})
        print(f"{k}/{len(ids)} {time.time() - t0:.0f}s")

    with open("results/robust_pipeline_test.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    get = lambda m, t, s: np.array([r["delta_e_ab"] for r in out if r["model"] == m and r["type"] == t and r["severity"] == s])
    print(f"\ntest dE_ab at {args.side}px, clean input: " + ", ".join(f"{m} {get(m, 'clean', 0.0).mean():.2f}" for m in OURS))
    print("\nby damage type, severity " + " / ".join(f"{s:g}" for s in args.levels) + ":")
    for t in args.types:
        print(t)
        for m in OURS:
            v = [get(m, t, s).mean() for s in args.levels]
            print(f"  {m}: " + " ".join(f"{x:.2f}" for x in v) + f" | slope {np.polyfit(args.levels, v, 1)[0]:+.2f}")
    top = max(args.levels)
    print(f"\ndoes the residual still help at severity {top:g}? (cast + residual minus cast, paired)")
    for t in args.types:
        d = get("cast + residual", t, top) - get("cast (k64)", t, top)
        print(f"{t}: {d.mean():+.2f}, better on {(d < 0).sum()}/{len(d)}, p={wilcoxon(d).pvalue:.2g}")

    nc = (len(args.types) + 1) // 2
    fig, axs = plt.subplots(2, nc, figsize=(3.2 * nc, 6.4), sharey=True, squeeze=False)
    for ax, t in zip(axs.flat, args.types):
        for m, col in zip(OURS, OURS_COLS):
            ax.plot(args.levels, [get(m, t, s).mean() for s in args.levels], marker="o", ms=4, lw=2, color=col, label=m)
            ax.axhline(get(m, "clean", 0.0).mean(), color=col, lw=1, ls=":")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_xlabel("severity")
    for ax in axs.flat[len(args.types):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("test dE_ab")
    axs.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("our pipeline on damaged input (dotted = clean input)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/robust_pipeline.png", dpi=180)
    print(f"\nwrote results/robust_pipeline_test.csv and {FIG_DIR}/robust_pipeline.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="siggraph17", choices=["eccv16", "siggraph17", "ours"])
    ap.add_argument("--types", nargs="+", default=CORE + EXTRA)
    ap.add_argument("--levels", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=693)
    ap.add_argument("--side", type=int, default=512, help="ours only")
    args = ap.parse_args()
    if args.model == "ours":
        warnings.filterwarnings("ignore")
        os.makedirs(FIG_DIR, exist_ok=True)
        return ours(args)

    out_csv = f"results_robustness_{args.model}.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = (colorizers.siggraph17(pretrained=True) if args.model == "siggraph17"
           else colorizers.eccv16(pretrained=True)).eval().to(device)

    meta = load_meta()
    autos = sorted(i for i, m in meta.items()
                   if "color" in m.get("medium", "").lower()
                   and "hand-color" not in m.get("medium", "").lower()
                   and os.path.exists(os.path.join(IMG_DIR, i + ".jpg")))
    if args.limit:
        autos = autos[:args.limit]

    total = len(autos) * len(args.types) * len(args.levels)
    print(f"device: {device}  model: {args.model}")
    print(f"{len(autos)} autochromes x {len(args.types)} types x {len(args.levels)} levels "
          f"= {total} colorizations")

    rows = []
    t0 = time.time()
    done = 0

    for iid in autos:
        ref_u8 = np.asarray(Image.open(os.path.join(IMG_DIR, iid + ".jpg")).convert("RGB"))
        ref = ref_u8.astype(np.float32) / 255.0
        c_ref = colourfulness(ref)

        for dtype in args.types:
            for sev in args.levels:
                dgr, _, _ = degrade(ref_u8, image_seed(args.seed, iid), [dtype], sev)
                pred = colorize(net, dgr, device)
                rows.append({
                    "id": iid,
                    "type": dtype,
                    "severity": sev,
                    "delta_e_ab": delta_e_ab(ref, pred),
                    "colourfulness_pred": colourfulness(pred),
                    "colourfulness_ref": c_ref,
                })
                done += 1
                if done % 100 == 0:
                    print(f"  {done}/{total}  ({time.time() - t0:.0f}s)")

    print(f"\n{total} colorizations in {time.time() - t0:.0f}s")

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_csv}")

    by = defaultdict(list)
    for r in rows:
        by[(r["type"], r["severity"])].append(r)

    print(f"\nMEAN deltaE_ab BY TYPE AND SEVERITY")
    header = "type".ljust(16) + "".join(f"{s:>9.2f}" for s in args.levels) + "     slope"
    print(header)
    print("-" * len(header))

    slopes = {}
    for dtype in args.types:
        means = [np.mean([r["delta_e_ab"] for r in by[(dtype, s)]]) for s in args.levels]
        slope = np.polyfit(args.levels, means, 1)[0]
        slopes[dtype] = slope
        print(dtype.ljust(16) + "".join(f"{m:>9.2f}" for m in means) + f"{slope:>10.2f}")

    print("\nmost damaging to colorization (by slope):")
    for dtype, s in sorted(slopes.items(), key=lambda kv: -kv[1])[:3]:
        print(f"  {dtype}: +{s:.2f} deltaE_ab per unit severity")

    print("\nMEAN predicted/reference COLOURFULNESS BY TYPE AND SEVERITY")
    h2 = "type".ljust(16) + "".join(f"{s:>9.2f}" for s in args.levels)
    print(h2)
    print("-" * len(h2))
    for dtype in args.types:
        ratios = [np.mean([r["colourfulness_pred"] / max(r["colourfulness_ref"], 1e-6)
                           for r in by[(dtype, s)]]) for s in args.levels]
        print(dtype.ljust(16) + "".join(f"{x:>9.0%}" for x in ratios))

    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    for dtype in args.types:
        means = [np.mean([r["delta_e_ab"] for r in by[(dtype, s)]]) for s in args.levels]
        ax[0].plot(args.levels, means, marker="o", label=dtype, lw=1.8)
    ax[0].set_xlabel("degradation severity")
    ax[0].set_ylabel("mean deltaE_ab")
    ax[0].set_title(f"colorization error vs input degradation ({args.model})")
    ax[0].legend(fontsize=8, ncol=2)
    ax[0].grid(alpha=0.3)

    for dtype in args.types:
        ratios = [np.mean([r["colourfulness_pred"] / max(r["colourfulness_ref"], 1e-6)
                           for r in by[(dtype, s)]]) for s in args.levels]
        ax[1].plot(args.levels, ratios, marker="o", label=dtype, lw=1.8)
    ax[1].axhline(1.0, color="k", ls="--", lw=1, label="true colourfulness")
    ax[1].set_xlabel("degradation severity")
    ax[1].set_ylabel("predicted / reference colourfulness")
    ax[1].set_title("saturation response to degradation")
    ax[1].legend(fontsize=8, ncol=2)
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/robustness_sweep_{args.model}.png", dpi=150)
    plt.close(fig)
    print(f"\nWrote {FIG_DIR}/robustness_sweep_{args.model}.png")


if __name__ == "__main__":
    main()