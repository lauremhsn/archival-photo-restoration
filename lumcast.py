"""does the cast depend on brightness. global vs linear in L vs 2 or 3 bins, same bits each, post-hoc on the plain fine-tune."""
import argparse
import csv
import warnings

import numpy as np
from PIL import Image
from skimage import color

from bits import kmeans
from condcolor.protocol import load_truth, recombine, split_ids

REPS = ["global", "linear", "bins2", "bins3"]
KS = [4, 8, 16, 64]


def bins(L, nb):
    edges = np.quantile(L, np.linspace(0, 1, nb + 1)[1:-1])  # from the grey input only
    return np.digitize(L, edges)


def fit(rep, L, ab, step=4):
    """ab anchors (n_anchors, 2) for this representation."""
    Ls, abs_ = L[::step, ::step].ravel(), ab[::step, ::step].reshape(-1, 2)
    if rep == "global":
        return abs_.mean(0)[None]
    if rep == "linear":
        t = Ls / 100.0 - 0.5
        X = np.stack([np.ones_like(t), t], 1)
        c, *_ = np.linalg.lstsq(X, abs_, rcond=None)
        return np.stack([c[0] - 0.5 * c[1], c[0] + 0.5 * c[1]])  # colour at the dark end, at the light end
    nb = int(rep[-1])
    bi = bins(Ls, nb)
    return np.stack([abs_[bi == j].mean(0) if np.any(bi == j) else abs_.mean(0) for j in range(nb)])


def field(rep, anchors, L):
    """the anchors turned back into a per-pixel ab map."""
    if rep == "global":
        return np.broadcast_to(anchors[0], L.shape + (2,))
    if rep == "linear":
        t = (L / 100.0)[..., None]
        return anchors[0] * (1 - t) + anchors[1] * t
    return anchors[bins(L, int(rep[-1]))]


def de_after(lab_t, ab):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb = np.clip(color.lab2rgb(np.concatenate([lab_t[..., :1], ab], 2)), 0, 1)
    return float(np.sqrt(((color.rgb2lab(rgb)[..., 1:] - lab_t[..., 1:]) ** 2).sum(-1)).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sig17ft_none")
    args = p.parse_args()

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
    E = {f"{r}_{k}": [] for r in REPS for k in KS + ["exact"]}
    none = []
    for n, iid in enumerate(ids, 1):
        truth = load_truth(iid)
        pred = np.asarray(Image.open(f"outputs/{args.model}/{iid}.png").convert("RGB"), dtype=np.float32) / 255.0
        _, lab_t, lab_o = recombine(truth, pred)
        L, ab = lab_t[..., 0], lab_o[..., 1:]
        none.append(float(np.sqrt(((ab - lab_t[..., 1:]) ** 2).sum(-1)).mean()))
        for r in REPS:
            tf, pf = fit(r, L, lab_t[..., 1:]), fit(r, L, ab)
            base = ab - field(r, pf, L)
            E[f"{r}_exact"].append(de_after(lab_t, base + field(r, tf, L)))
            for k in KS:
                c = books[(r, k)]
                q = c[np.argmin(((c - tf.ravel()) ** 2).sum(1))].reshape(tf.shape)
                E[f"{r}_{k}"].append(de_after(lab_t, base + field(r, q, L)))
        if n % 10 == 0:
            print(f"{n}/{len(ids)}")

    print(f"\n{args.model}, no hint: {np.mean(none):.2f}")
    print("dE_ab by representation (anchors x 2 numbers) and bits (one codeword index):")
    print("rep: " + " ".join(f"{int(np.log2(k))}bits" for k in KS) + " exact")
    for r in REPS:
        print(f"{r}: " + " ".join(f"{np.mean(E[f'{r}_{k}']):.2f}" for k in KS) + f" {np.mean(E[f'{r}_exact']):.2f}")
    with open(f"results/lumcast_{args.model}_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "none"] + list(E))
        for j, iid in enumerate(ids):
            w.writerow([iid, f"{none[j]:.4f}"] + [f"{E[c][j]:.4f}" for c in E])
    print(f"wrote results/lumcast_{args.model}_test.csv")


if __name__ == "__main__":
    main()
