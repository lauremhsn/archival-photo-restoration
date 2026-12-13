"""#41: one archivist word vs N true-colour clicks, through siggraph17's hint input. no training."""
import argparse
import csv
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.stats import wilcoxon
from skimage import color

import baseline as b
from condcolor import data
from condcolor.predict import token_keys
from condcolor.protocol import load_truth, score_image, split_ids, summarise

HW = 256
P = 5
KS = [1, 2, 5, 10, 20, 50]
WORD_KS = [1, 5, 20]
NO, YES = -0.5, 0.5  # mask values from zhang's training code (mask_cent = .5)
BLUE, RED, INK2, GRID = "#2a78d6", "#e34948", "#52514e", "#e6e5e1"


def centres():
    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    return [np.array([np.mean([float(r["a_mean"]) for r in rows if r["split"] == "train" and r["token"] == t]),
                      np.mean([float(r["b_mean"]) for r in rows if r["split"] == "train" and r["token"] == t])])
            for t in data.TOKENS]


def locations(iid, n=max(KS)):
    rng = np.random.default_rng(zlib.crc32(iid.encode()))
    h = np.clip(rng.normal((HW - P + 1) / 2, (HW - P + 1) / 4, n), 0, HW - P).astype(int)
    w = np.clip(rng.normal((HW - P + 1) / 2, (HW - P + 1) / 4, n), 0, HW - P).astype(int)
    return list(zip(h, w))


def run(net, tens_l_orig, tens_l_rs, hint_ab, mask, dev):
    with torch.no_grad():
        out = net(tens_l_rs.to(dev), hint_ab.to(dev), mask.to(dev)).cpu()
    return np.clip(b.colorizers.postprocess_tens(tens_l_orig, out), 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save", nargs="*", default=[], help="conditions to also write as pngs to outputs/hint_<cond>/")
    p.add_argument("--ckpt", help="fine-tuned weights, e.g. checkpoints/sig17ft/best.pt")
    p.add_argument("--tag", default="", help="suffix on results and figure so #41 isnt overwritten")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = b.colorizers.siggraph17(pretrained=True).eval().to(dev)
    if args.ckpt:
        net.load_state_dict(torch.load(args.ckpt, map_location=dev))
        net.eval()
    ids = split_ids("test")
    tok = dict(zip(ids, token_keys(ids, "oracle")))
    wrong = dict(zip(ids, token_keys(ids, "wrong")))
    cen = centres()
    auto = {r["id"]: r["autochrome"] for r in csv.DictReader(open(data.SPLIT, encoding="utf-8"))}

    rows = {}
    for n, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        u8 = (truth * 255).round().astype(np.uint8)
        grey = np.stack([np.asarray(Image.fromarray(u8).convert("L"))] * 3, axis=2)
        tens_l_orig, tens_l_rs = b.colorizers.preprocess_img(grey, HW=(HW, HW))
        ab_t = color.rgb2lab(b.colorizers.resize_img(u8, HW=(HW, HW)) / 255.0)[..., 1:]
        locs = locations(iid)

        def sparse(k, ab_fn):
            hint, mask = torch.zeros(1, 2, HW, HW), torch.full((1, 1, HW, HW), NO)
            for h, w in locs[:k]:
                hint[0, :, h:h + P, w:w + P] = torch.tensor(ab_fn(h, w), dtype=torch.float32)[:, None, None]
                mask[0, :, h:h + P, w:w + P] = YES
            return hint, mask

        def dense(ab):
            return (torch.tensor(ab, dtype=torch.float32)[None, :, None, None].expand(1, 2, HW, HW).clone(),
                    torch.full((1, 1, HW, HW), YES))

        true_ab = lambda h, w: ab_t[h:h + P, w:w + P].reshape(-1, 2).mean(0)
        conds = {
            "none_wrapper": (torch.zeros(1, 2, HW, HW), torch.zeros(1, 1, HW, HW)),
            "none": (torch.zeros(1, 2, HW, HW), torch.full((1, 1, HW, HW), NO)),
            "word_dense_oracle": dense(cen[tok[iid]]),
            "word_dense_wrong": dense(cen[wrong[iid]]),
            "word5_wrong": sparse(5, lambda h, w: cen[wrong[iid]]),
        }
        for k in WORD_KS:
            conds[f"word{k}_oracle"] = sparse(k, lambda h, w: cen[tok[iid]])
        for k in KS:
            conds[f"click{k}"] = sparse(k, true_ab)

        for name, (hint, mask) in conds.items():
            pred = run(net, tens_l_orig, tens_l_rs, hint, mask, dev)
            rows.setdefault(name, []).append({"id": iid, **score_image(truth, pred)})
            if name in args.save:
                d = Path(f"outputs/hint{args.tag}_{name}")
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray((pred * 255).round().astype(np.uint8)).save(d / f"{iid}.png")
        if n % 10 == 0:
            print(f"{n}/{len(ids)}")

    Path("results").mkdir(exist_ok=True)
    for name, rr in rows.items():
        with open(f"results/hint{args.tag}_{name}_test.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)

    E = {k: np.array([r["delta_e_ab"] for r in v]) for k, v in rows.items()}
    grey = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open("results/grey_reference_test.csv"))}
    E["grey"] = np.array([grey[i] for i in ids])
    print(f"\nsiggraph17 hints, {args.ckpt or 'pretrained'}, n={len(ids)}, dE_ab")
    for k in E:
        extra = f" colourful {100 * summarise(rows[k])['sat']:.0f}%" if k in rows else ""
        print(f"{k}: {E[k].mean():.2f}{extra}")

    def t(a, c, m=None):
        m = np.ones(len(ids), bool) if m is None else m
        d = E[a][m] - E[c][m]
        return f"{a} vs {c}: {d.mean():+.2f} p={wilcoxon(d).pvalue:.2g}"
    print("\ntests:")
    for a, c in [("none", "none_wrapper"), ("none", "grey"), ("word_dense_oracle", "none"), ("word_dense_oracle", "word_dense_wrong"),
                 ("word5_oracle", "none"), ("word5_oracle", "word5_wrong"), ("word_dense_oracle", "grey"), ("click5", "word5_oracle")]:
        print(t(a, c))
    na = np.array([auto[i] == "0" for i in ids])
    print(f"non-autochrome (n={na.sum()}): {t('word_dense_oracle', 'none', na)}")

    curve = np.array([E[f"click{k}"].mean() for k in KS])
    print("\nexchange rate (where each word condition lands on the clicks curve):")
    for wname in ["word_dense_oracle"] + [f"word{k}_oracle" for k in WORD_KS]:
        v = E[wname].mean()
        beat = np.where(curve <= v)[0]  # first k whose clicks do at least as well as the word
        if not len(beat):
            print(f"{wname} {v:.2f}: worth more than {KS[-1]} clicks (best clicks {curve.min():.2f})")
        elif beat[0] == 0:
            print(f"{wname} {v:.2f}: worth 1 click or less ({curve[0]:.2f})")
        else:
            i = beat[0]
            lk = np.interp(v, [curve[i], curve[i - 1]], [np.log(KS[i]), np.log(KS[i - 1])])
            print(f"{wname} {v:.2f}: about {np.exp(lk):.1f} clicks")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(KS, curve, "o-", color=BLUE, lw=2, ms=6, label="true-colour clicks (oracle)")
    ax.axhline(E["none"].mean(), color=INK2, lw=1, ls=":", label="no hint")
    ax.axhline(E["grey"].mean(), color=INK2, lw=1, ls="--", label="grey")
    ax.axhline(E["word_dense_oracle"].mean(), color=RED, lw=2, label="one word (cast token)")
    cast = Path("results/condunet_cast_real_oracle_test.csv")
    if cast.exists():
        cv = np.mean([float(r["delta_e_ab"]) for r in csv.DictReader(open(cast))])
        ax.axhline(cv, color=RED, lw=1, ls="-.", label="one word, our token UNet (#32)")
    ax.set_xscale("log")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("number of clicks", fontsize=9, color=INK2)
    ax.set_ylabel(f"mean dE_ab, {len(ids)} test images", fontsize=9, color=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(f"figures/hint_probe{args.tag}.png", dpi=200)
    print(f"wrote results/hint{args.tag}_*_test.csv + figures/hint_probe{args.tag}.png")


if __name__ == "__main__":
    main()
