"""what the models look at. saliency: which parts of the grey drive the automatic model's colour (smoothgrad).
hint gain: how much of a change in the cast hint reaches each pixel of the cast model's output."""
import argparse
import csv
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from skimage import color
from skimage.transform import resize

import baseline as b
from bits import kmeans
from condcolor import data
from condcolor.protocol import load_truth, split_ids
from finetune_cast import hints
from finetune_sig17 import set_mode

DELTA = 15.0  # hint nudge in ab units
EDGES = np.arange(0, 101, 10)


def sig17(ck, dev):
    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev))
    set_mode(net, False)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def grey_in(iid, dev):
    u8 = (load_truth(iid) * 255).round().astype(np.uint8)
    l_orig, l_rs = b.colorizers.preprocess_img(u8, HW=(256, 256))
    return u8, l_rs.to(dev)


def saliency(net, l, dev, n=16, sd=2.0):
    h, m = (x.to(dev) for x in hints([None]))
    g = torch.zeros_like(l)
    for _ in range(n):
        x = (l + sd * torch.randn_like(l)).requires_grad_(True)
        ab = net(x, h, m)
        torch.sqrt((ab ** 2).sum(1) + 1e-6).mean().backward()
        g += x.grad.abs()
    return (g / n)[0, 0].cpu().numpy()


@torch.no_grad()
def gain(net, l, c, dev):
    outs = []
    for d in ([0, 0], [DELTA, 0], [0, DELTA]):
        h, m = hints([np.asarray(c) + d])
        outs.append(net(l, h.to(dev), m.to(dev))[0].cpu().numpy())
    o, oa, ob = outs
    return 0.5 * ((oa[0] - o[0]) + (ob[1] - o[1])) / DELTA, o


def norm(x):
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="photos for the figure, default 5 spread over the automatic ranking")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    auto, cast = sig17("checkpoints/sig17ft/best.pt", dev), sig17("checkpoints/sig17ft_cast/best.pt", dev)
    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    mean = {r["id"]: np.array([float(r["a_mean"]), float(r["b_mean"])]) for r in rows}
    book = kmeans(np.array([mean[r["id"]] for r in rows if r["split"] == "train"]), 64)
    ids = split_ids("test")

    # gain against brightness, every test photo
    per, rho, table = [], [], []
    for iid in ids:
        _, l = grey_in(iid, dev)
        c = book[((book - mean[iid]) ** 2).sum(1).argmin()]
        g, _ = gain(cast, l, c, dev)
        L = l[0, 0].cpu().numpy()
        k = np.clip(np.digitize(L, EDGES) - 1, 0, len(EDGES) - 2)
        per.append([g[k == i].mean() if (k == i).sum() > 50 else np.nan for i in range(len(EDGES) - 1)])
        r = spearmanr(L.ravel(), g.ravel()).statistic
        rho.append(r)
        table.append({"id": iid, "mean_gain": float(g.mean()), "spearman_gain_vs_L": float(r)})
    per, rho = np.array(per), np.array(rho)
    with open("results/explain_gain_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"hint gain (1 = pixel follows the cast fully), {len(ids)} test photos:")
    print(f"mean {np.mean([t['mean_gain'] for t in table]):.2f}, by L bin: "
          + " ".join(f"{EDGES[i]}-{EDGES[i + 1]} {np.nanmean(per[:, i]):.2f}" for i in range(len(EDGES) - 1)))
    print(f"spearman gain vs L per photo: median {np.median(rho):+.2f}, positive on {(rho > 0).sum()}/{len(rho)}")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    mid = (EDGES[:-1] + EDGES[1:]) / 2
    ax.fill_between(mid, np.nanpercentile(per, 25, 0), np.nanpercentile(per, 75, 0), color="#257de0", alpha=0.2, lw=0)
    ax.plot(mid, np.nanmean(per, 0), color="#257de0", lw=2, marker="o", ms=4)
    ax.set_xlabel("lightness L of the pixel")
    ax.set_ylabel("hint gain")
    ax.set_title("how much of the cast reaches each pixel (mean, IQR over test photos)", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("figures/explain_gain_vs_L.png", dpi=180)

    # maps for a few photos
    if a.ids:
        pick = a.ids
    else:
        de = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open("results/sig17ft_none_test.csv", encoding="utf-8"))}
        order = sorted(ids, key=lambda i: de[i])
        pick = [order[int(q * (len(order) - 1))] for q in np.linspace(0, 1, 5)]
    cols = ["grey", "saliency (automatic)", "cast render", "hint gain"]
    fig, axs = plt.subplots(len(pick), 4, figsize=(12, 2.6 * len(pick)), squeeze=False)
    for r_, iid in enumerate(pick):
        u8, l = grey_in(iid, dev)
        s = saliency(auto, l, dev)
        c = book[((book - mean[iid]) ** 2).sum(1).argmin()]
        g, o = gain(cast, l, c, dev)
        L = l[0, 0].cpu().numpy()
        lab = np.concatenate([L[..., None], o.transpose(1, 2, 0)], 2)
        rgb = np.clip(color.lab2rgb(lab), 0, 1)
        shape = (256, round(256 * u8.shape[1] / u8.shape[0]))  # back to the photo's aspect
        for c_, im in enumerate([L / 100, norm(s), rgb, g]):
            im = resize(im, shape, order=1)
            ax = axs[r_, c_]
            if c_ == 3:
                hm = ax.imshow(im, cmap="viridis", vmin=0, vmax=1.2)
            else:
                ax.imshow(im, cmap="gray" if c_ == 0 else ("magma" if c_ == 1 else None), vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if r_ == 0:
                ax.set_title(cols[c_], fontsize=10)
        axs[r_, 0].set_ylabel(iid, fontsize=8)
    fig.colorbar(hm, ax=axs[:, 3], fraction=0.04, label="gain")
    fig.savefig("figures/explain_maps.png", dpi=150, bbox_inches="tight")
    print("wrote results/explain_gain_test.csv, figures/explain_gain_vs_L.png, figures/explain_maps.png")


if __name__ == "__main__":
    main()
