"""how different are the candidates really. per image: spread between renders, how much of it is one global shift,
effective number of directions (pca participation ratio), and best-of-K' for random subsets (redundancy)."""
import argparse

import numpy as np

SUBSETS = [2, 4, 8, 16, 32, 64]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("caches", nargs="+", default=["cache/cast64_test.npz"])
    args = p.parse_args()
    for path in args.caches:
        z = np.load(path)
        de, th = z["de"].astype(np.float64), z["thumbs"].astype(np.float64)
        n, k = de.shape
        pair, glob, pr, ncomp = [], [], [], []
        for i in range(n):
            x = th[i].reshape(k, 2, -1)
            pair.append(np.sqrt(((x[:, None] - x[None]) ** 2).sum(2)).mean())
            xc = x - x.mean(0)
            g = xc.mean(2, keepdims=True)  # each render's global offset from the average render
            glob.append(float((g ** 2).sum() * x.shape[2] / max((xc ** 2).sum(), 1e-12)))
            lam = np.linalg.svd(xc.reshape(k, -1), compute_uv=False) ** 2
            pr.append(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-12))
            ncomp.append(int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.9) + 1))
        rng = np.random.default_rng(693)
        cover = {}
        for s in [s for s in SUBSETS if s <= k]:
            cover[s] = np.mean([[de[i, rng.choice(k, s, replace=False)].min() for _ in range(50)] for i in range(n)])
        print(f"\n{path}: {n} images, {k} candidates")
        print(f"mean distance between two renders: {np.mean(pair):.2f} dE")
        print(f"share of the spread that is a global shift: {100 * np.mean(glob):.0f}%")
        print(f"effective directions (participation ratio): {np.mean(pr):.2f}, components for 90%: {np.mean(ncomp):.1f}")
        print("best of a random subset of size: " + ", ".join(f"{s}: {v:.2f}" for s, v in cover.items()))


if __name__ == "__main__":
    main()
