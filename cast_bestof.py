"""best-of-K for the cast model, so it gets the same pick-the-closest advantage as the learned code."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import baseline as b
from bits import kmeans
from condcolor import data
from condcolor.protocol import evaluate_dir, split_ids
from finetune_cast import hints
from finetune_sig17 import prep, set_mode

KS = [8, 64]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    split = ap.parse_args().split
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    train_means = np.array([[float(r["a_mean"]), float(r["b_mean"])] for r in rows if r["split"] == "train"])
    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    net.load_state_dict(torch.load("checkpoints/sig17ft_cast/best.pt", map_location=dev))
    set_mode(net, False)
    test = split_ids(split)
    for k in KS:
        c = kmeans(train_means, k)
        out = Path(f"outputs/sig17ft_cast_best{k}")
        out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for iid in test:
                l_orig, l_rs, ab = prep(iid)
                l1, ab1 = l_rs[None].to(dev), ab[None].to(dev)
                err = []
                for ch in np.array_split(c, max(1, k // 8)):
                    h, msk = hints(list(ch))
                    pred = net(l1.expand(len(ch), -1, -1, -1), h.to(dev), msk.to(dev))
                    err += torch.sqrt(((pred - ab1) ** 2).sum(1)).mean((1, 2)).tolist()
                h, msk = hints([c[int(np.argmin(err))]])
                pred = net(l1, h.to(dev), msk.to(dev)).cpu()
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, pred), 0, 1)
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / f"{iid}.png")
        print(f"best of {k}: {evaluate_dir(out, split)['delta_e_ab']:.2f}")


if __name__ == "__main__":
    main()
