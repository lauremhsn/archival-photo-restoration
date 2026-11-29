"""Counterfactual cast-token grid (#35): grey input | cool | neutral | warm | truth.

Each row is one test image coloured three times by the #32 model with the token forced
(predict.py --token cool|neutral|warm). The column matching the image's true token is framed;
every output has its dE_ab underneath.

Needs outputs/condunet_cast_real_<cool|neutral|warm> and their results CSVs.

Usage
  python -m condcolor.token_grid                       # default rows
  python -m condcolor.token_grid --ids 2019705469 ...  # pick your own
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from condcolor import data
from condcolor.compare import load
from condcolor.protocol import load_truth, recombine

# 2 cool, 2 neutral, 1 warm where the true word clearly wins, then 1 where it loses
DEFAULT_IDS = ["2019705469", "2019705658", "2019705548", "2019705604", "2019705652", "2019705714"]
FRAME = "#1a9850"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    ap.add_argument("--run", default="condunet_cast_real")
    ap.add_argument("--figure", default="figures/condunet_cast_token_grid.png")
    args = ap.parse_args()

    tokens = data.load_tokens()
    scores = {t: load(f"{args.run}_{t}", "test") for t in data.TOKENS}
    cols = ["greyscale input", *data.TOKENS, "truth"]
    fig, ax = plt.subplots(len(args.ids), len(cols), figsize=(2.4 * len(cols), 2.2 * len(args.ids)),
                           squeeze=False)
    for r, iid in enumerate(args.ids):
        truth = load_truth(iid)
        true_tok = data.TOKENS[tokens[iid]]
        imgs = [np.repeat(truth.mean(axis=2, keepdims=True), 3, axis=2)]
        for t in data.TOKENS:
            pred = np.asarray(Image.open(Path("outputs") / f"{args.run}_{t}" / f"{iid}.png").convert("RGB"),
                              dtype=np.float32) / 255.0
            imgs.append(recombine(truth, pred)[0])
        imgs.append(truth)
        best = min(data.TOKENS, key=lambda t: scores[t][iid])
        for c, img in enumerate(imgs):
            a = ax[r, c]
            a.imshow(img)
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.set_title(cols[c], fontsize=10)
            if 1 <= c <= 3:
                t = data.TOKENS[c - 1]
                a.set_xlabel(f"ΔE {scores[t][iid]:.1f}" + (" (best)" if t == best else ""), fontsize=8,
                             fontweight="bold" if t == best else "normal")
                for s in a.spines.values():
                    s.set_visible(t == true_tok)
                    s.set_color(FRAME)
                    s.set_linewidth(3.5)
        ax[r, 0].set_ylabel(f"{iid}\ntrue: {true_tok}", fontsize=8)
    fig.suptitle("One archivist word changes the colours  (green frame = the photo's true cast)",
                 fontsize=11)
    fig.tight_layout()
    Path(args.figure).parent.mkdir(exist_ok=True)
    fig.savefig(args.figure, dpi=120)
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
