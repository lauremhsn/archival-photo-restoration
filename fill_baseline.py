"""colourise just the given ids with all 4 baselines, same code path as baseline.py tier A."""
import argparse
import os

import numpy as np
import torch
from PIL import Image

import baseline as b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="+")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for model in ("eccv16", "siggraph17"):
        net = (b.colorizers.siggraph17(pretrained=True) if model == "siggraph17"
               else b.colorizers.eccv16(pretrained=True)).eval().to(device)
        for pre in (False, True):
            b.PREPROCESS = pre
            tag = f"{model}_pre" if pre else model
            out_dir = f"outputs/baseline_{tag}"
            os.makedirs(out_dir, exist_ok=True)
            for iid in args.ids:
                orig = np.asarray(Image.open(os.path.join(b.IMG_DIR, f"{iid}.jpg")).convert("RGB"))
                grey_rgb = np.stack([np.asarray(Image.fromarray(orig).convert("L"))] * 3, axis=2)
                pred = b.colorize(net, grey_rgb, device)
                Image.fromarray((pred * 255).astype(np.uint8)).save(os.path.join(out_dir, f"{iid}_pred.jpg"))
                print(f"{tag} {iid} done")


if __name__ == "__main__":
    main()
