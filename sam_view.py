"""sam regions on tier b photos (grey), saved as boundary overlays + cached for showcase."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.segmentation import mark_boundaries

from region_edit4 import partition, sam_gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--ckpt", default="checkpoints/sam_vit_b_01ec64.pth")
    ap.add_argument("--model", default="vit_b")
    a = ap.parse_args()
    gen = sam_gen(a.ckpt, a.model)
    Path("outputs/showcase").mkdir(parents=True, exist_ok=True)
    Path("cache/sam").mkdir(parents=True, exist_ok=True)
    for p in a.images:
        im = Image.open(p).convert("L")
        im.thumbnail((a.side, a.side), Image.LANCZOS)
        g = np.asarray(im)
        with torch.no_grad():
            seg = partition(gen.generate(np.repeat(g[..., None], 3, 2)), g.shape, 0.001, 128)
        name = Path(p).stem
        np.save(f"cache/sam/tierb_{name}_{a.side}.npy", seg.astype(np.int16))
        ov = mark_boundaries(np.repeat(g[..., None], 3, 2) / 255, seg, color=(1, 0.2, 0.2))
        Image.fromarray((ov * 255).round().astype(np.uint8)).save(f"outputs/showcase/{name}_sam.jpg", quality=92)
        print(f"{name}: {seg.max() + 1} regions")


if __name__ == "__main__":
    main()
