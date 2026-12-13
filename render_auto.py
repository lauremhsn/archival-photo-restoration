"""render plain sig17ft with no hint for train/val so the residual net can learn on the automatic output."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import baseline as b
from condcolor.protocol import evaluate_dir, split_ids
from finetune_sig17 import hints, prep, set_mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sig17ft/best.pt")
    ap.add_argument("--out", default="sig17ft_none")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    net.load_state_dict(torch.load(a.ckpt, map_location=dev))
    set_mode(net, False)
    out = Path(f"outputs/{a.out}")
    out.mkdir(parents=True, exist_ok=True)
    for sp in a.splits:
        with torch.no_grad():
            for iid in split_ids(sp):
                l_orig, l_rs, _ = prep(iid)
                h, m = hints(1, None, [None])
                pred = net(l_rs[None].to(dev), h.to(dev), m.to(dev)).cpu()
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, pred), 0, 1)
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / f"{iid}.png")
        print(f"{sp}: {evaluate_dir(out, sp)['delta_e_ab']:.2f}")


if __name__ == "__main__":
    main()
