"""fine-tune siggraph17 with a continuous colour cast through its hint channel.
each sample gets its true image-mean ab quantised to a random K (or exact, or none), so one model covers every bit level."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import baseline as b
from bits import kmeans
from condcolor import data
from condcolor.protocol import evaluate_dir, split_ids
from finetune_sig17 import FROZEN, HW, NO, YES, prep, set_mode

KS = [2, 4, 8, 16, 32, 64]
LEVELS = KS + ["exact"]
VAL_CONDS = ["none", "k2", "k8", "exact"]


def quantise(m, level, books):
    if level is None:
        return None
    if level == "exact":
        return m
    c = books[level]
    return c[np.argmin(((c - m) ** 2).sum(1))]


def farthest(m, c):
    return c[np.argmax(((c - m) ** 2).sum(1))]


def hints(casts):
    n = len(casts)
    h = torch.zeros(n, 2, HW, HW)
    msk = torch.full((n, 1, HW, HW), NO)
    for k, c in enumerate(casts):
        if c is not None:
            h[k] = torch.tensor(c, dtype=torch.float32)[:, None, None]
            msk[k] = YES
    return h, msk


def cond_cast(cond, m, books, tok_c):
    if cond == "none":
        return None
    if cond == "exact":
        return m
    if cond == "token3":
        return tok_c
    if cond == "k8_wrong":
        return farthest(m, books[8])
    return quantise(m, int(cond[1:]), books)


def val_de(net, items, mean, books, dev):
    set_mode(net, False)
    out = {c: [] for c in VAL_CONDS}
    with torch.no_grad():
        for j in range(0, len(items), 16):
            batch = items[j:j + 16]
            l = torch.stack([x[1] for x in batch]).to(dev)
            ab = torch.stack([x[2] for x in batch]).to(dev)
            for c in VAL_CONDS:
                h, msk = hints([cond_cast(c, mean[x[3]], books, None) for x in batch])
                pred = net(l, h.to(dev), msk.to(dev))
                out[c] += torch.sqrt(((pred - ab) ** 2).sum(1)).mean((1, 2)).tolist()
    return {c: float(np.mean(v)) for c, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--drop", type=float, default=0.25, help="share of samples with no hint")
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--seed", type=int, default=693)
    args = p.parse_args()
    name = "sig17ft_cast"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    mean = {r["id"]: np.array([float(r["a_mean"]), float(r["b_mean"])]) for r in rows}
    tok = {r["id"]: r["token"] for r in rows}
    train_means = np.array([mean[r["id"]] for r in rows if r["split"] == "train"])
    books = {k: kmeans(train_means, k) for k in KS}
    tok_c = {t: train_means[[tok[r["id"]] == t for r in rows if r["split"] == "train"]].mean(0) for t in data.TOKENS}

    train_ids = split_ids("train")[: args.overfit or None]
    val_ids = [] if args.overfit else split_ids("val")
    print(f"loading {len(train_ids)} train + {len(val_ids)} val")
    tr = [(*prep(i), i) for i in train_ids]
    va = [(*prep(i), i) for i in val_ids]

    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    for n_ in FROZEN:
        for q in getattr(net, n_).parameters():
            q.requires_grad = False
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=args.lr)
    ck = Path(f"checkpoints/{name}")
    ck.mkdir(parents=True, exist_ok=True)

    if not args.overfit:
        v = val_de(net, va, mean, books, dev)
        print("epoch 0 (zero-shot) val dE " + " ".join(f"{c} {x:.2f}" for c, x in v.items()))
    best, bad = float("inf"), 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        set_mode(net, True)
        order = rng.permutation(len(tr))
        losses = []
        for j in range(0, len(order), args.bs):
            batch = [tr[k] for k in order[j:j + args.bs]]
            l = torch.stack([x[1] for x in batch])
            ab = torch.stack([x[2] for x in batch])
            if rng.random() < 0.5:
                l, ab = l.flip(-1), ab.flip(-1)
            levels = [None if rng.random() < args.drop else LEVELS[rng.integers(len(LEVELS))] for _ in batch]
            h, msk = hints([quantise(mean[x[3]], lv, books) for x, lv in zip(batch, levels)])
            pred = net(l.to(dev), h.to(dev), msk.to(dev))
            loss = F.smooth_l1_loss(pred / 110.0, ab.to(dev) / 110.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        msg = f"epoch {ep} loss {np.mean(losses):.4f} {time.time() - t0:.0f}s"
        if args.overfit:
            print(msg)
            continue
        v = val_de(net, va, mean, books, dev)
        score = float(np.mean(list(v.values())))
        print(f"{msg} val dE " + " ".join(f"{c} {x:.2f}" for c, x in v.items()) + f" avg {score:.2f}")
        if score < best:
            best, bad = score, 0
            torch.save(net.state_dict(), ck / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"no val gain for {args.patience} epochs, stopping")
                break
    if args.overfit:
        print("overfit check done, loss should be heading to ~0")
        return

    print(f"best val avg {best:.2f}, predicting test")
    net.load_state_dict(torch.load(ck / "best.pt", map_location=dev))
    set_mode(net, False)
    test = split_ids("test")
    conds = ["none"] + [f"k{k}" for k in KS] + ["exact", "token3", "k8_wrong"]
    summary = {}
    for cname in conds:
        out = Path(f"outputs/{name}_{cname}")
        out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for iid in test:
                l_orig, l_rs, _ = prep(iid)
                h, msk = hints([cond_cast(cname, mean[iid], books, tok_c[tok[iid]])])
                pred = net(l_rs[None].to(dev), h.to(dev), msk.to(dev)).cpu()
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, pred), 0, 1)
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / f"{iid}.png")
        summary[cname] = evaluate_dir(out)["delta_e_ab"]
    print("\ntest dE_ab by condition:")
    for c, v in summary.items():
        print(f"{c}: {v:.2f}")


if __name__ == "__main__":
    main()
