"""#43: the catalogue can't describe colour, but can it find a photo that has it? retrieve train neighbours by metadata, borrow their colour."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon
from skimage.color import lab2rgb, rgb2lab

K = 5
MEDIUM_WORDS = ("color", "autochrome", "negative", "slide", "transparenc", "glass", "film", "lantern", "dry plate")
STOP = set("the a an and of in on at to from with by for near view looking general showing its his her their".split())


def terms_place(r):
    ts = [t.strip() for t in (r["location"] + ";" + r["subject"]).split(";") if t.strip()]
    return {t for t in ts if not any(w in t for w in MEDIUM_WORDS)}


def terms_title(r):
    return {w for w in re.findall(r"[a-z]+", r["title"].lower()) if len(w) > 2 and w not in STOP}


def terms_medium(r):
    return {r["medium"].strip()}


def neighbours(qid, pool, keyf, meta, idf, rng):
    q = keyf(meta[qid])
    scores = []
    for pid in pool:
        p = keyf(meta[pid])
        inter, union = q & p, q | p
        s = sum(idf.get(t, 0) for t in inter) / max(sum(idf.get(t, 0) for t in union), 1e-9)
        scores.append(s)
    scores = np.array(scores)
    if scores.max() <= 0:
        return []
    order = np.lexsort((rng.random(len(pool)), -scores))  # ties broken at random, seeded
    return [pool[i] for i in order[:K] if scores[i] > 0]


def visual_neighbours(pool, test):
    # clip image embeddings of the greyscale versions, both sides, cosine top-k
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    from condcolor.text import CLIP_NAME
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = CLIPImageProcessor.from_pretrained(CLIP_NAME)
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME).eval().to(dev)

    @torch.no_grad()
    def embed(ids):
        out = []
        for j in range(0, len(ids), 32):
            ims = [Image.open(f"data/matson/images/{i}.jpg").convert("L").convert("RGB") for i in ids[j:j + 32]]
            e = model(**proc(images=ims, return_tensors="pt").to(dev)).image_embeds
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        return torch.cat(out).numpy()

    sim = embed(test) @ embed(pool).T
    return {q: [pool[i] for i in np.argsort(-sim[j])[:K]] for j, q in enumerate(test)}


def de_clipped(lab_t, ab):
    lab = np.concatenate([lab_t[..., :1], ab], axis=2)
    out = rgb2lab(np.clip(lab2rgb(lab), 0, 1))
    return float(np.sqrt(((out[..., 1:] - lab_t[..., 1:]) ** 2).sum(-1)).mean())


def load_lab(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return rgb2lab(np.asarray(im, dtype=np.float64) / 255.0), im.size


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", default="outputs/condunet_none", help="no-token output to shift")
    p.add_argument("--seed", type=int, default=693)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    meta = {r["id"]: r for r in csv.DictReader(open("matson.csv", encoding="utf-8"))}
    cast = {r["id"]: r for r in csv.DictReader(open("splits/cast_tokens.csv", encoding="utf-8"))}
    split = list(csv.DictReader(open("splits/colour_split.csv", encoding="utf-8")))
    train = [r["id"] for r in split if r["split"] == "train"]
    test = [r["id"] for r in split if r["split"] == "test"]
    auto = {r["id"]: r["autochrome"] for r in split}
    ab = {i: np.array([float(cast[i]["a_mean"]), float(cast[i]["b_mean"])]) for i in cast}

    tb = np.array([ab[i][1] for i in train])
    t1, t2 = np.quantile(tb, [1 / 3, 2 / 3])
    TOK = ["cool", "neutral", "warm"]
    tok_of = lambda b: TOK[int(b > t1) + int(b > t2)]
    centre = {t: np.mean([ab[i] for i in train if cast[i]["token"] == t], axis=0) for t in TOK}
    glob = np.mean([ab[i] for i in train], axis=0)

    keys = {"place": terms_place, "title": terms_title, "medium": terms_medium}
    borrowed, coverage = {}, {}
    for name, f in keys.items():
        df = Counter(t for i in train for t in f(meta[i]))
        idf = {t: np.log(len(train) / c) + 1e-3 for t, c in df.items()}
        borrowed[name], coverage[name] = {}, 0
        for q in test:
            nb = neighbours(q, train, f, meta, idf, rng)
            coverage[name] += bool(nb)
            borrowed[name][q] = np.mean([ab[i] for i in nb], axis=0) if nb else glob
    vis = visual_neighbours(train, test)
    borrowed["visual"] = {q: np.mean([ab[i] for i in vis[q]], axis=0) for q in test}
    borrowed["random"] = {q: np.mean([ab[i] for i in rng.choice(train, K, replace=False)], axis=0) for q in test}
    borrowed["global"] = {q: glob for q in test}
    print(f"retrieval pool: {len(train)} train images, k={K}, test n={len(test)}")
    for name in keys:
        print(f"{name}: matched {coverage[name]}/{len(test)} (rest fall back to the global mean)")

    # token route: borrowed colour -> token -> rola's forced-token scores, no inference
    forced = {t: {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/condunet_cast_real_{t}_test.csv"))} for t in TOK}
    ref = {n: {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open(f"results/condunet_cast_real_{n}_test.csv"))} for n in ("none", "oracle", "wrong")}
    grey = {r["id"]: float(r["delta_e_ab"]) for r in csv.DictReader(open("results/grey_reference_test.csv"))}
    T = {n: np.array([ref[n][q] for q in test]) for n in ref}
    T["grey"] = np.array([grey[q] for q in test])
    acc = {}
    for name, bmap in borrowed.items():
        toks = [tok_of(bmap[q][1]) for q in test]
        acc[name] = np.mean([t == cast[q]["token"] for t, q in zip(toks, test)])
        T[name] = np.array([forced[t][q] for t, q in zip(toks, test)])

    # shift route: move the no-token output's mean ab to the borrowed colour
    S = {n: [] for n in ["none", "oracle_bin"] + list(borrowed)}
    pred_dir = Path(args.pred)
    for n, q in enumerate(test, 1):
        gt, size = load_lab(f"data/matson/images/{q}.jpg")
        pr, _ = load_lab(pred_dir / f"{q}.png", size)
        pr[..., 0] = gt[..., 0]
        m = pr[..., 1:].reshape(-1, 2).mean(0)
        S["none"].append(de_clipped(gt, pr[..., 1:]))
        S["oracle_bin"].append(de_clipped(gt, pr[..., 1:] + centre[cast[q]["token"]] - m))
        for name, bmap in borrowed.items():
            S[name].append(de_clipped(gt, pr[..., 1:] + bmap[q] - m))
        if n % 10 == 0:
            print(f"shift {n}/{len(test)}")
    S = {k: np.array(v) for k, v in S.items()}

    na = np.array([auto[q] == "0" for q in test])
    routes = list(borrowed)
    alpha = 0.05 / (2 * len(routes))

    def t(D, a, b, m=None):
        m = np.ones(len(test), bool) if m is None else m
        d = D[a][m] - D[b][m]
        return d.mean(), wilcoxon(d).pvalue

    print(f"\ntoken route (retrieved colour -> token -> token unet #32), bonferroni alpha={alpha:.4f}")
    print(f"reference: none {T['none'].mean():.2f}, oracle {T['oracle'].mean():.2f}, wrong {T['wrong'].mean():.2f}, grey {T['grey'].mean():.2f}")
    for name in routes:
        d, pv = t(T, name, "none")
        print(f"{name}: {T[name].mean():.2f}, token right {100 * acc[name]:.0f}%, vs none {d:+.2f} p={pv:.2g}")
    print(f"\nshift route on {pred_dir.name} (none should match its protocol score)")
    print(f"none {S['none'].mean():.2f}, oracle bin centre {S['oracle_bin'].mean():.2f}")
    for name in routes:
        d, pv = t(S, name, "none")
        print(f"{name}: {S[name].mean():.2f}, vs none {d:+.2f} p={pv:.2g}")

    print("\nthe question: does metadata retrieval beat the controls?")
    for D, lab in ((T, "token"), (S, "shift")):
        for name in ("place", "title", "medium", "visual"):
            for ctrl in ("random", "global"):
                d, pv = t(D, name, ctrl)
                print(f"{lab} {name} vs {ctrl}: {d:+.2f} p={pv:.2g}")
    for name in ("place", "title", "visual"):
        d, pv = t(T, name, "none", na)
        print(f"non-autochrome (n={na.sum()}), token {name} vs none: {d:+.2f} p={pv:.2g}")

    out = Path("results/retrieval_test.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = [f"tok_{k}" for k in T] + [f"shift_{k}" for k in S]
        w.writerow(["id"] + cols)
        for j, q in enumerate(test):
            w.writerow([q] + [f"{T[k][j]:.4f}" for k in T] + [f"{S[k][j]:.4f}" for k in S])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
