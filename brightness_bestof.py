"""best-of-K for the brightness-dependent casts, post-hoc on the plain fine-tune (global included, same protocol).
picks the closest candidate on a 256px copy, then scores only the pick at full res."""
import csv

import numpy as np
from PIL import Image
from skimage import color

from bits import kmeans
from condcolor.protocol import load_truth, recombine, split_ids
from lumcast import REPS, de_after, field, fit

KS = [8, 64]
SMALL = 256
MODEL = "sig17ft_none"


def shrink(x, w, h):
    return np.stack([np.asarray(Image.fromarray(x[..., c].astype(np.float32)).resize((w, h), Image.BOX))
                     for c in range(x.shape[-1])], -1)


def main():
    print("fitting train anchors")
    train = {r: [] for r in REPS}
    for n, iid in enumerate(split_ids("train"), 1):
        lab = color.rgb2lab(load_truth(iid))
        for r in REPS:
            train[r].append(fit(r, lab[..., 0], lab[..., 1:]).ravel())
        if n % 100 == 0:
            print(f"  {n} train")
    books = {(r, k): kmeans(np.array(train[r]), k) for r in REPS for k in KS}

    ids = split_ids("test")
    E = {f"{r}_best{k}": [] for r in REPS for k in KS}
    for n, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        pred = np.asarray(Image.open(f"outputs/{MODEL}/{iid}.png").convert("RGB"), dtype=np.float32) / 255.0
        _, lab_t, lab_o = recombine(truth, pred)
        L, ab = lab_t[..., 0], lab_o[..., 1:]
        h, w = L.shape
        s = SMALL / max(h, w)
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        Ls = shrink(L[..., None], sw, sh)[..., 0]
        ts, ps = shrink(lab_t[..., 1:], sw, sh), shrink(ab, sw, sh)
        for r in REPS:
            pf = fit(r, L, ab)
            base_s = ps - field(r, pf, Ls)
            for k in KS:
                c = books[(r, k)]
                shape = pf.shape
                err = [np.sqrt(((base_s + field(r, cw.reshape(shape), Ls) - ts) ** 2).sum(-1)).mean() for cw in c]
                pick = c[int(np.argmin(err))].reshape(shape)
                E[f"{r}_best{k}"].append(de_after(lab_t, ab - field(r, pf, L) + field(r, pick, L)))
        if n % 10 == 0:
            print(f"{n}/{len(ids)}")

    print(f"\n{MODEL} shifted, best of K codewords:")
    print("rep: " + " ".join(f"best{k}" for k in KS))
    for r in REPS:
        print(f"{r}: " + " ".join(f"{np.mean(E[f'{r}_best{k}']):.2f}" for k in KS))
    with open("results/brightness_bestof_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + list(E))
        for j, iid in enumerate(ids):
            w.writerow([iid] + [f"{E[c][j]:.4f}" for c in E])
    print("wrote results/brightness_bestof_test.csv")


if __name__ == "__main__":
    main()
