"""twenty questions over cached candidates. truth only simulates the answers and scores.
strategies: one-shot, hard balanced, hard perceptual, bayesian. noise: none, flips, perceptual."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NOISES = [("none", None), ("flip0.1", 0.1), ("flip0.2", 0.2), ("perc1", 1.0), ("perc2", 2.0)]
SESSION = [("sflip0.1", 0.1), ("sflip0.2", 0.2)]
COLS = {"oneshot": "#52514e", "balanced": "#9a9893", "perceptual": "#2e9e6b", "bayes_info": "#e34948", "bayes_risk": "#2a78d6"}
INK2, GRID = "#52514e", "#e6e5e1"


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def answer(dA, dB, noise, rng):
    """True = archivist says A is closer."""
    kind, v = noise
    right = dA <= dB
    if kind == "none":
        return right
    if kind.startswith("flip"):
        return right if rng.random() >= v else not right
    return rng.random() < sig((dB - dA) / v)


def medoid(idx, D):
    sub = D[np.ix_(idx, idx)]
    return idx[int(sub.sum(1).argmin())]


def split_balanced(idx, feats):
    f = feats[idx]
    ax = int(f.var(0).argmax())
    order = idx[np.argsort(f[:, ax], kind="stable")]
    return order[: len(order) // 2], order[len(order) // 2:]


def split_perceptual(idx, D):
    a = idx[int(D[np.ix_(idx, idx)].sum(1).argmax())]  # farthest-point start
    bb = idx[int(D[a, idx].argmax())]
    for _ in range(10):
        ga = idx[D[a, idx] <= D[bb, idx]]
        gb = idx[D[a, idx] > D[bb, idx]]
        if len(ga) == 0 or len(gb) == 0:
            break
        a, bb = medoid(ga, D), medoid(gb, D)
    if len(ga) == 0 or len(gb) == 0:
        return idx[: len(idx) // 2], idx[len(idx) // 2:]
    return ga, gb


def hard_search(d, D, feats, nq, noise, rng, how):
    idx, picks = np.arange(len(d)), []
    for _ in range(nq):
        if len(idx) > 1:
            A, B = split_balanced(idx, feats) if how == "balanced" else split_perceptual(idx, D)
            ra, rb = medoid(A, D), medoid(B, D)
            idx = A if answer(d[ra], d[rb], noise, rng) else B
        picks.append(medoid(idx, D))
    return picks


def bayes_search(d, D, nq, noise, rng, objective, tau_m=1.0):
    k = len(d)
    pi = np.full(k, 1.0 / k)
    I, J = np.triu_indices(k, 1)
    like = sig((D[:, J] - D[:, I]).T / tau_m)  # (pairs, k): P(answer A | candidate c is right)
    picks = []
    for _ in range(nq):
        pa = like * pi
        pb = (1 - like) * pi
        za, zb = pa.sum(1, keepdims=True), pb.sum(1, keepdims=True)
        if objective == "risk":
            ra = (pa @ D).min(1)  # unnormalised expected loss of the best action after answer A
            rb = (pb @ D).min(1)
            score = ra + rb
        else:
            na, nb = pa / np.maximum(za, 1e-12), pb / np.maximum(zb, 1e-12)
            ent = lambda q: -(q * np.log(np.maximum(q, 1e-12))).sum(1)
            score = za[:, 0] * ent(na) + zb[:, 0] * ent(nb)
        q = int(score.argmin())
        i, j = I[q], J[q]
        pi = like[q] * pi if answer(d[i], d[j], noise, rng) else (1 - like[q]) * pi
        pi /= pi.sum()
        picks.append(int((pi @ D).argmin()))  # bayes action
    return picks


def oneshot(d, noise, rng):
    kind, v = noise
    if kind == "none":
        return int(d.argmin())
    if kind.startswith("flip"):
        if rng.random() >= v:
            return int(d.argmin())
        others = np.delete(np.arange(len(d)), d.argmin())
        return int(rng.choice(others))
    p = np.exp(-(d - d.min()) / v)
    return int(rng.choice(len(d), p=p / p.sum()))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--cache", default="cache/cast64_test.npz")
    pa.add_argument("--nq", type=int, default=8)
    pa.add_argument("--reps", type=int, default=10, help="simulated archivists per image when answers are noisy")
    args = pa.parse_args()
    z = np.load(args.cache)
    ids, de, th = z["ids"], z["de"].astype(np.float64), z["thumbs"].astype(np.float64)
    n, k = de.shape
    name = Path(args.cache).stem.replace("_test", "")
    print(f"{name}: {n} images, {k} candidates, best-of-{k} {de.min(1).mean():.2f}, random pick {de.mean():.2f}")

    strategies = ["balanced", "perceptual", "bayes_info", "bayes_risk"]
    res = {(s, nz[0]): np.zeros((n, args.nq)) for s in strategies for nz in NOISES + SESSION}
    one = {nz[0]: np.zeros(n) for nz in NOISES + SESSION}
    nearby = {p: np.zeros(n) for p in (0.1, 0.2)}
    for i in range(n):
        t = th[i]
        flat = t.reshape(k, 2, -1)
        D = np.sqrt(((flat[:, None] - flat[None]) ** 2).sum(2)).mean(2)  # mean ab distance between renders
        feats = flat.mean(2)  # global mean ab of each render
        d = de[i]
        for nz in NOISES:
            reps = 1 if nz[0] == "none" else args.reps
            for r in range(reps):
                rng = np.random.default_rng([i, r])
                one[nz[0]][i] += d[oneshot(d, nz, rng)] / reps
                for s in strategies:
                    if s.startswith("bayes"):
                        picks = bayes_search(d, D, args.nq, nz, rng, s.split("_")[1])
                    else:
                        picks = hard_search(d, D, feats, args.nq, nz, rng, s)
                    res[(s, nz[0])][i] += d[picks] / reps
        for sn, ps in SESSION:
            for r in range(args.reps):
                rng = np.random.default_rng([i, r, 1])
                one[sn][i] += d[oneshot(d, ("flip", ps), rng)] / args.reps
                for b in range(1, args.nq + 1):
                    nz = ("flip", 1 - (1 - ps) ** (1 / b))  # per-answer rate so b answers give ps
                    for s in strategies:
                        if s.startswith("bayes"):
                            picks = bayes_search(d, D, b, nz, rng, s.split("_")[1])
                        else:
                            picks = hard_search(d, D, feats, b, nz, rng, s)
                        res[(s, sn)][i, b - 1] += d[picks[-1]] / args.reps
        srt = np.sort(d)
        for p in nearby:
            nearby[p][i] = (1 - p) * srt[0] + p * srt[1]
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{n}")

    print(f"\none-shot best-of-{k} (pick among all at once):")
    for nz in NOISES + SESSION:
        print(f"{nz[0]}: {one[nz[0]].mean():.2f}")
    for p in nearby:
        print(f"nearby mistakes, p={p} (wrong = second best): {nearby[p].mean():.2f}")
    print("\nsequential questions, dE_ab after 1..{0} answers:".format(args.nq))
    for nz in NOISES + SESSION:
        print(f"-- noise {nz[0]}")
        for s in strategies:
            print(f"{s}: " + " ".join(f"{x:.2f}" for x in res[(s, nz[0])].mean(0)))

    Path("results").mkdir(exist_ok=True)
    with open(f"results/questions_{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "noise"] + [f"q{j + 1}" for j in range(args.nq)])
        for nz in NOISES + SESSION:
            w.writerow(["oneshot", nz[0]] + [f"{one[nz[0]].mean():.4f}"] * args.nq)
            for s in strategies:
                w.writerow([s, nz[0]] + [f"{x:.4f}" for x in res[(s, nz[0])].mean(0)])
    print(f"wrote results/questions_{name}.csv")
    np.savez(f"results/questions_{name}_perimage.npz", ids=ids,
             **{f"oneshot_{nz}": v for nz, v in one.items()},
             **{f"{s}_{nz}": v for (s, nz), v in res.items()})
    print(f"wrote results/questions_{name}_perimage.npz")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    x = np.arange(1, args.nq + 1)
    for ax, nzname, title in ((axes[0], "none", "archivist always right"), (axes[1], "perc1", "perceptual noise, tau = 1")):
        ax.axhline(one[nzname].mean(), color=COLS["oneshot"], lw=1, ls="--", label=f"one-shot best of {k}")
        for s in strategies:
            ax.plot(x, res[(s, nzname)].mean(0), "o-", color=COLS[s], lw=2, ms=4, label=s.replace("_", ", "))
        ax.set_title(title, fontsize=9, color=INK2)
        ax.set_xlabel("questions answered", fontsize=9, color=INK2)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].set_ylabel(f"mean dE_ab, {n} test images", fontsize=9, color=INK2)
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"figures/questions_{name}.png", dpi=200)
    print(f"wrote figures/questions_{name}.png")


if __name__ == "__main__":
    main()
