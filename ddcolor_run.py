"""#42: ddcolor (iccv 2023) on the test split -> outputs/<name>/<id>.png, then score with protocol."""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DDColor"))
from ddcolor import DDColor  # noqa: E402
from huggingface_hub import PyTorchModelHubMixin  # noqa: E402

from condcolor.protocol import load_truth, split_ids  # noqa: E402


class DDColorHF(DDColor, PyTorchModelHubMixin):
    def __init__(self, config=None, **kwargs):
        if isinstance(config, dict):
            kwargs = {**config, **kwargs}
        super().__init__(**kwargs)


@torch.no_grad()
def colourise(model, rgb_u8, size, dev):
    # same steps as ddcolor's ColorizationPipeline, plus a clip before uint8 (theirs wraps around)
    img = rgb_u8[..., ::-1].astype(np.float32) / 255.0
    h, w = img.shape[:2]
    orig_l = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, :1]
    l = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2Lab)[:, :, :1]
    grey = cv2.cvtColor(np.concatenate([l, l * 0, l * 0], -1), cv2.COLOR_LAB2RGB)
    ab = model(torch.from_numpy(grey.transpose(2, 0, 1)).float()[None].to(dev)).cpu()
    ab = F.interpolate(ab, size=(h, w))[0].numpy().transpose(1, 2, 0)
    bgr = cv2.cvtColor(np.concatenate([orig_l, ab], -1).astype(np.float32), cv2.COLOR_LAB2BGR)
    return (np.clip(bgr, 0, 1)[..., ::-1] * 255).round().astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["ddcolor_paper", "ddcolor_modelscope"])
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ids = split_ids(args.split)

    for name in args.models:
        model = DDColorHF.from_pretrained(f"piddnad/{name}").to(dev).eval()
        out = Path(f"outputs/{name}")
        out.mkdir(parents=True, exist_ok=True)
        for n, iid in enumerate(ids, 1):
            u8 = (load_truth(iid) * 255).round().astype(np.uint8)
            grey = np.stack([np.asarray(Image.fromarray(u8).convert("L"))] * 3, axis=2)
            Image.fromarray(colourise(model, grey, args.size, dev)).save(out / f"{iid}.png")
            if n % 10 == 0:
                print(f"{name} {n}/{len(ids)}")
        print(f"{name} done -> {out}")
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
