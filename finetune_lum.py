"""cast model, but the hint depends on brightness: colour at the dark end and at the light end, blended by L.
warm start from the cast model. levels: K codewords (2..64), exact, global (both ends equal) or none."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import baseline as b
from bits import kmeans
from condcolor.protocol import evaluate_dir, split_ids
from finetune_sig17 import FROZEN, HW, NO, YES, prep, set_mode
from lumcast import fit

KS = [2, 4, 8, 16, 32, 64]
LEVELS = KS + ["exact", "global"]
VAL = ["none", "k8", "k64", "exact"]


def anchors_of(l, ab):
    """(2, 2) ab at the dark and light ends, fitted on the 256px truth."""
    return fit("linear", l[0].numpy(), ab.permute(1, 2, 0).numpy(), step=2)


def quant(an, level, books):
    if level is None:
        return None
    if level == "exact":
        return an
    if level == "global":
        m = an.mean(0)
        return np.stack([m, m])
    c = books[level]
    return c[np.argmin(((c - an.ravel()) ** 2).sum(1))].reshape(2, 2)


def hints(l, ans):
    """l (n,1,H,W) in 0..100, ans list of (2,2) or None -> hint, mask."""
    n = l.shape[0]
    t = l / 100.0
    h = torch.zeros(n, 2, HW, HW, device=l.device)
    m = torch.full((n, 1, HW, HW), NO, device=l.device)
    for i, a in enumerate(ans):
        if a is not None:
            a = torch.tensor(a, dtype=torch.float32, device=l.device)
            h[i] = a[0][:, None, None] * (1 - t[i]) + a[1][:, None, None] * t[i]
            m[i] = YES
    return h, m


def cond(name, an, books):
    if name == "none":
        return None
    if name in ("exact", "global"):
        return quant(an, name, books)
    return quant(an, int(name[1:]), books)


def val_de(net, va, books, dev):
    set_mode(net, False)
    out = {c: [] for c in VAL}
    with torch.no_grad():
        for j in range(0, len(va), 16):
            batch = va[j:j + 16]
            l = torch.stack([x[1] for x in batch]).to(dev)
            ab = torch.stack([x[2] for x in batch]).to(dev)
            for c in VAL:
                h, m = hints(l, [cond(c, x[4], books) for x in batch])
                out[c] += torch.sqrt(((net(l, h, m) - ab) ** 2).sum(1)).mean((1, 2)).tolist()
    return {c: float(np.mean(v)) for c, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="checkpoints/sig17ft_cast/best.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--drop", type=float, default=0.25)
    p.add_argument("--test-only", action="store_true")
    p.add_argument("--seed", type=int, default=693)
    args = p.parse_args()
    name = "sig17ft_lum"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train_ids, val_ids = split_ids("train"), split_ids("val")
    print(f"loading {len(train_ids)} train + {len(val_ids)} val")
    tr = [(*prep(i), i) for i in train_ids]
    tr = [(*x, anchors_of(x[1], x[2])) for x in tr]
    books = {k: kmeans(np.array([x[4].ravel() for x in tr]), k) for k in KS}

    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    net.load_state_dict(torch.load(args.init, map_location=dev))
    for n_ in FROZEN:
        for q in getattr(net, n_).parameters():
            q.requires_grad = False
    ck = Path(f"checkpoints/{name}")
    ck.mkdir(parents=True, exist_ok=True)

    if not args.test_only:
        va = [(*prep(i), i) for i in val_ids]
        va = [(*x, anchors_of(x[1], x[2])) for x in va]
        opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=args.lr)
        v = val_de(net, va, books, dev)
        print("epoch 0 (cast model) val dE " + " ".join(f"{c} {x:.2f}" for c, x in v.items()))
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
                    l, ab = l.flip(-1), ab.flip(-1)  # anchors depend on L only, so they survive the flip
                l, ab = l.to(dev), ab.to(dev)
                lv = [None if rng.random() < args.drop else LEVELS[rng.integers(len(LEVELS))] for _ in batch]
                h, m = hints(l, [quant(x[4], q, books) for x, q in zip(batch, lv)])
                loss = F.smooth_l1_loss(net(l, h, m) / 110.0, ab / 110.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            v = val_de(net, va, books, dev)
            score = float(np.mean(list(v.values())))
            print(f"epoch {ep} loss {np.mean(losses):.4f} {time.time() - t0:.0f}s val dE "
                  + " ".join(f"{c} {x:.2f}" for c, x in v.items()) + f" avg {score:.2f}")
            if score < best:
                best, bad = score, 0
                torch.save(net.state_dict(), ck / "best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"no val gain for {args.patience} epochs, stopping")
                    break
        print(f"best val avg {best:.2f}, predicting test")

    net.load_state_dict(torch.load(ck / "best.pt", map_location=dev))
    set_mode(net, False)
    test = split_ids("test")
    conds = ["none", "global", "k8", "k64", "exact", "best8", "best64"]
    for c in conds:
        Path(f"outputs/{name}_{c}").mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for iid in test:
            l_orig, l_rs, ab = prep(iid)
            an = anchors_of(l_rs, ab)
            l1, ab1 = l_rs[None].to(dev), ab[None].to(dev)
            for c in conds:
                if c.startswith("best"):
                    cw = books[int(c[4:])]
                    err = []
                    for ch in np.array_split(cw, max(1, len(cw) // 8)):
                        h, m = hints(l1.expand(len(ch), -1, -1, -1), [x.reshape(2, 2) for x in ch])
                        err += torch.sqrt(((net(l1.expand(len(ch), -1, -1, -1), h, m) - ab1) ** 2).sum(1)).mean((1, 2)).tolist()
                    a = cw[int(np.argmin(err))].reshape(2, 2)
                else:
                    a = cond(c, an, books)
                h, m = hints(l1, [a])
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, net(l1, h, m).cpu()), 0, 1)
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(f"outputs/{name}_{c}/{iid}.png")
    summary = {c: evaluate_dir(Path(f"outputs/{name}_{c}"))["delta_e_ab"] for c in conds}
    print("\ntest dE_ab (trained cast model for comparison: k8 8.03, k64 7.24, exact 7.03, best8 7.68, best64 6.76):")
    for c, v in summary.items():
        print(f"{c}: {v:.2f}")


if __name__ == "__main__":
    main()
