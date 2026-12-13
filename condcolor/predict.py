"""Run a trained conditioned UNet on whole images and write protocol-ready predictions.

The model sees the full photo (not a crop): L is resized so the short side is --size and both
sides are multiples of 16 (the UNet halves the size four times); the predicted ab is then
upsampled to the original size and combined with the original L. The PNGs this writes go
through condcolor.protocol exactly like any other model's output.

Caption modes (#18): real | none (empty caption) | shuffled (another image's caption).
Token modes (#32, token models only): oracle | wrong | none  -> outputs/<run>_<captions>_<token>.
Forced tokens (#35 grid): cool | neutral | warm give every image that same token.
Tier B (#40): --split tier_b colours the greyscale scans in splits/tier_b.csv (no ground truth;
real captions come from data/cache/clip_text_tier_b.pt, built with condcolor.text).

Usage
  python -m condcolor.predict checkpoints/condunet/best.pt --split test --captions real
  python -m condcolor.protocol outputs/condunet_real
"""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import color

from condcolor import data, text
from condcolor.data import AB_SCALE
from condcolor.model import CondUNet
from condcolor.protocol import load_truth, split_ids

TIER_B_LIST = Path("splits/tier_b.csv")
TIER_B_DIR = Path("data/matson/tier_b")
TIER_B_TEXT = Path("data/cache/clip_text_tier_b.pt")


def caption_keys(ids, mode):
    if mode == "real":
        return list(ids)
    if mode == "none":
        return [None] * len(ids)
    if mode == "shuffled":  # fixed derangement, same as data.ColourPairs
        return list(ids[1:]) + list(ids[:1])
    raise ValueError(mode)


def token_keys(ids, mode, seed=693, names=data.TOKENS):
    """Cast-token index per image (#32). oracle = its own label; wrong = one of the other two
    classes, drawn with a fixed seed; none = the "no token" slot. With names=data.SHADES, wrong =
    a shade of another word, wrong_shade = the other shade of the right word."""
    tokens = data.load_tokens(names)
    if mode == "oracle":
        return [tokens[i] for i in ids]
    if mode == "none":
        return [len(names)] * len(ids)
    if mode in names:  # forced: the same token for every image (#35)
        return [names.index(mode)] * len(ids)
    if names is data.SHADES and mode == "wrong_shade":
        return [tokens[i] ^ 1 for i in ids]  # shades are stored in pairs
    if names is data.SHADES and mode == "wrong":
        rng = np.random.RandomState(seed)
        return [int(rng.choice([t for t in range(len(names)) if t // 2 != tokens[i] // 2])) for i in ids]
    if mode == "wrong":
        rng = np.random.RandomState(seed)
        return [int(rng.choice([t for t in range(len(data.TOKENS)) if t != tokens[i]])) for i in ids]
    raise ValueError(mode)


@torch.no_grad()
def predict_rgb(net, truth_rgb, feat, mask, size=256, dev="cuda", token=None):
    """Full-image colorization: returns RGB at the original resolution with the original L.
    token: cast-token index for a model trained with --tokens (None = "no token")."""
    h, w = truth_rgb.shape[:2]
    lab = color.rgb2lab(truth_rgb)
    s = size / min(h, w)
    nh, nw = max(16, round(h * s / 16) * 16), max(16, round(w * s / 16) * 16)
    L = torch.from_numpy(lab[..., 0].astype(np.float32))[None, None] / 50.0 - 1.0
    L_small = F.interpolate(L, size=(nh, nw), mode="bilinear", align_corners=False).to(dev)
    tok = None if token is None else torch.tensor([token], device=dev)
    ab = net(L_small, feat[None].to(dev), mask[None].to(dev), tok)
    ab = F.interpolate(ab, size=(h, w), mode="bilinear", align_corners=False)[0].cpu().numpy()
    out = np.concatenate([lab[..., :1], ab.transpose(1, 2, 0) * AB_SCALE], axis=2)
    with warnings.catch_warnings():  # out-of-gamut Lab values are clipped; the warning is noise
        warnings.simplefilter("ignore")
        return np.clip(color.lab2rgb(out), 0, 1)


def load_model(ckpt, dev):
    c = torch.load(ckpt, map_location=dev)
    # checkpoints from before the padding option were trained with zero padding
    net = CondUNet(**{"padding": "zeros", **c["model_args"]}).to(dev).eval()
    net.load_state_dict(c["model"])
    return net, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "tier_b"])
    ap.add_argument("--captions", default="real", choices=["real", "none", "shuffled"])
    ap.add_argument("--token", choices=["oracle", "wrong", "wrong_shade", "none", *data.TOKENS, *data.SHADES],
                    help="cast token, for models trained with --tokens (#32)")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out", help="default outputs/<run>_<captions>[_<token>]")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, c = load_model(args.ckpt, dev)
    if bool(net.n_tokens) != bool(args.token):
        raise SystemExit("--token is required for a token model and not allowed otherwise")
    names = data.SHADES if net.n_tokens == len(data.SHADES) else data.TOKENS
    if args.token and args.token not in ("oracle", "wrong", "none", *names) \
            and not (names is data.SHADES and args.token == "wrong_shade"):
        raise SystemExit(f"this model's tokens are {', '.join(names)}")
    if args.split == "tier_b" and args.token in ("oracle", "wrong", "wrong_shade"):
        raise SystemExit("Tier B has no true cast label: use --token cool|neutral|warm|none")
    suffix = f"_{args.token}" if args.token else ""
    tier = "_tier_b" if args.split == "tier_b" else ""
    out = Path(args.out or f"outputs/{c['run']}{tier}_{args.captions}{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    if args.split == "tier_b":
        table = text.load(TIER_B_TEXT)
        with open(TIER_B_LIST, encoding="utf-8") as f:
            ids = [r["id"] for r in csv.DictReader(f) if (TIER_B_DIR / f"{r['id']}.jpg").exists()]
        load_img = lambda i: np.asarray(Image.open(TIER_B_DIR / f"{i}.jpg").convert("RGB"), dtype=np.float32) / 255.0
    else:
        table = text.load()
        ids = split_ids(args.split)
        load_img = load_truth
    toks = token_keys(ids, args.token, names=names) if args.token else [None] * len(ids)
    for iid, key, tok in zip(ids, caption_keys(ids, args.captions), toks):
        feat, mask = table[key]
        rgb = predict_rgb(net, load_img(iid), feat, mask, args.size, dev, tok)
        Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / f"{iid}.png")
    print(f"wrote {len(ids)} predictions to {out}")


if __name__ == "__main__":
    main()
