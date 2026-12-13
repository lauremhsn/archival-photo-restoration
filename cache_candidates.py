"""render every candidate once and cache it: full-res dE_ab of each (protocol style) plus a 32x32 ab thumbnail
for distances between candidates. cast = the 64 cast codewords, mcl = the K learned proposals."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import baseline as b
from bits import kmeans
from condcolor import data
from condcolor.protocol import delta_e_ab, load_truth, recombine, split_ids
from finetune_cast import hints
from finetune_sig17 import prep, set_mode

THUMB = 32


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cast", "mcl"], default="cast")
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--fixed", action="store_true")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    train_means = np.array([[float(r["a_mean"]), float(r["b_mean"])] for r in rows if r["split"] == "train"])
    net = b.colorizers.siggraph17(pretrained=True).to(dev)

    if args.model == "cast":
        name = f"cast{args.k}"
        net.load_state_dict(torch.load("checkpoints/sig17ft_cast/best.pt", map_location=dev))
        codes = kmeans(train_means, args.k)

        def render(l1):
            out = []
            for ch in np.array_split(codes, max(1, args.k // 8)):
                h, msk = hints(list(ch))
                out.append(net(l1.expand(len(ch), -1, -1, -1), h.to(dev), msk.to(dev)))
            return torch.cat(out)
    else:
        from finetune_mcl import Proposals, render_all
        name = f"mcl{args.k}{'_fixed' if args.fixed else ''}"
        prop = Proposals(args.k, kmeans(train_means, args.k), fixed=args.fixed).to(dev)
        c = torch.load(f"checkpoints/sig17mcl_k{args.k}{'_fixed' if args.fixed else ''}/best.pt", map_location=dev)
        net.load_state_dict(c["net"])
        prop.load_state_dict(c["prop"])
        prop.eval()

        def render(l1):
            return render_all(net, prop, l1)[0]
    set_mode(net, False)

    ids = split_ids("test")
    de = np.zeros((len(ids), args.k), np.float32)
    thumbs = np.zeros((len(ids), args.k, 2, THUMB, THUMB), np.float16)
    true_thumbs = np.zeros((len(ids), 2, THUMB, THUMB), np.float16)
    with torch.no_grad():
        for n, iid in enumerate(ids):
            truth = load_truth(iid)
            l_orig, l_rs, ab = prep(iid)
            preds = render(l_rs[None].to(dev))  # (k, 2, HW, HW)
            thumbs[n] = F.adaptive_avg_pool2d(preds, THUMB).cpu().numpy()
            true_thumbs[n] = F.adaptive_avg_pool2d(ab[None], THUMB)[0].numpy()
            for k in range(args.k):
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, preds[k][None].cpu()), 0, 1)
                rgb = (rgb * 255).round().astype(np.float32) / 255.0  # same rounding as a saved png
                _, lab_t, lab_o = recombine(truth, rgb)
                de[n, k] = delta_e_ab(lab_t, lab_o)
            print(f"{n + 1}/{len(ids)} best {de[n].min():.2f} worst {de[n].max():.2f}")
    Path("cache").mkdir(exist_ok=True)
    np.savez_compressed(f"cache/{name}_test.npz", ids=np.array(ids), de=de, thumbs=thumbs, true_thumbs=true_thumbs)
    print(f"wrote cache/{name}_test.npz, best-of-{args.k} {de.min(1).mean():.2f}, mean candidate {de.mean():.2f}")


if __name__ == "__main__":
    main()
