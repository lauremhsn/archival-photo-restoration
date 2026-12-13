"""#44: fine-tune siggraph17 on the 456 train originals, optionally with the cast token through its hint channel.
#27: --source photo / hand trains on one kind of colour original only."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import color

import baseline as b
from condcolor import data
from condcolor.predict import token_keys
from condcolor.protocol import load_truth, split_ids

HW = 256
NO, YES = -0.5, 0.5
FROZEN = ["model1", "model2", "model3", "model4"]


def hand_coloured():
    """ids loc describes as photos of hand-coloured prints"""
    with open("matson.csv", encoding="utf-8") as f:
        return {r["id"] for r in csv.DictReader(f)
                if any(k in (r["notes"] + " " + r["medium"]).lower() for k in ("handcolor", "hand-color", "hand color"))}


def prep(iid):
    u8 = (load_truth(iid) * 255).round().astype(np.uint8)
    grey = np.stack([np.asarray(Image.fromarray(u8).convert("L"))] * 3, axis=2)
    l_orig, l_rs = b.colorizers.preprocess_img(grey, HW=(HW, HW))
    ab = color.rgb2lab(b.colorizers.resize_img(u8, HW=(HW, HW)) / 255.0)[..., 1:]
    return l_orig, l_rs[0], torch.tensor(ab.transpose(2, 0, 1), dtype=torch.float32)


def hints(n, centres, use):
    # dense token colour where use is true, no hint elsewhere
    h = torch.zeros(n, 2, HW, HW)
    m = torch.full((n, 1, HW, HW), NO)
    for k in range(n):
        if use[k] is not None:
            h[k] = torch.tensor(centres[use[k]], dtype=torch.float32)[:, None, None]
            m[k] = YES
    return h, m


def set_mode(net, train):
    net.train(train)
    for name in FROZEN:
        getattr(net, name).eval()


def val_de(net, items, centres, toks, dev, token):
    set_mode(net, False)
    out = []
    with torch.no_grad():
        for j in range(0, len(items), 16):
            batch = items[j:j + 16]
            l = torch.stack([x[1] for x in batch]).to(dev)
            ab = torch.stack([x[2] for x in batch]).to(dev)
            use = [toks[x[3]] for x in batch] if token else [None] * len(batch)
            h, m = hints(len(batch), centres, use)
            pred = net(l, h.to(dev), m.to(dev))
            out += torch.sqrt(((pred - ab) ** 2).sum(1)).mean((1, 2)).tolist()
    return float(np.mean(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--token", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--drop", type=float, default=0.5, help="share of samples trained with no token")
    p.add_argument("--overfit", type=int, default=0, help="train on this many images only, no val, no preds")
    p.add_argument("--ntrain", type=int, default=0, help="random subset of train, for the data-size check")
    p.add_argument("--source", default="all", choices=["all", "photo", "hand"], help="train only on photographic or only on hand-coloured originals")
    p.add_argument("--seed", type=int, default=693)
    args = p.parse_args()
    name = "sig17ft_token" if args.token else "sig17ft"
    if args.source != "all":
        name += f"_{args.source}"
    if args.ntrain:
        name += f"_n{args.ntrain}"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    tok = {r["id"]: data.TOKENS.index(r["token"]) for r in rows}
    centres = [np.mean([[float(r["a_mean"]), float(r["b_mean"])] for r in rows if r["split"] == "train" and r["token"] == t], axis=0)
               for t in data.TOKENS]

    train_ids = split_ids("train")[: args.overfit or None]
    if args.source != "all":
        hc = hand_coloured()
        train_ids = [i for i in train_ids if (i in hc) == (args.source == "hand")]
    if args.ntrain:
        train_ids = [str(i) for i in rng.permutation(train_ids)[: args.ntrain]]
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
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if not args.overfit:
        print(f"epoch 0 (pretrained, zero-shot) val dE {val_de(net, va, centres, tok, dev, args.token):.2f}")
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
            use = [tok[x[3]] if args.token and rng.random() >= args.drop else None for x in batch]
            h, m = hints(len(batch), centres, use)
            pred = net(l.to(dev), h.to(dev), m.to(dev))
            loss = F.smooth_l1_loss(pred / 110.0, ab.to(dev) / 110.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vram = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0
        msg = f"epoch {ep} loss {np.mean(losses):.4f} {time.time() - t0:.0f}s peak vram {vram:.2f}GB"
        if args.overfit:
            print(msg)
            continue
        v = val_de(net, va, centres, tok, dev, args.token)
        print(f"{msg} val dE {v:.2f}")
        if v < best:
            best, bad = v, 0
            torch.save(net.state_dict(), ck / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"no val gain for {args.patience} epochs, stopping")
                break
    if args.overfit:
        print("overfit check done, loss should be heading to ~0")
        return

    print(f"best val dE {best:.2f}, predicting test")
    net.load_state_dict(torch.load(ck / "best.pt", map_location=dev))
    set_mode(net, False)
    test = split_ids("test")
    conds = {"none": [None] * len(test)}
    if args.token:
        conds["oracle"] = [data.TOKENS.index(t) if isinstance(t, str) else t for t in token_keys(test, "oracle")]
        conds["wrong"] = [data.TOKENS.index(t) if isinstance(t, str) else t for t in token_keys(test, "wrong")]
    for cname, use in conds.items():
        out = Path(f"outputs/{name}_{cname}")
        out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for iid, u in zip(test, use):
                l_orig, l_rs, _ = prep(iid)
                h, m = hints(1, centres, [u])
                pred = net(l_rs[None].to(dev), h.to(dev), m.to(dev)).cpu()
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, pred), 0, 1)
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / f"{iid}.png")
        print(f"wrote {out}")
    print("now: python -m condcolor.protocol outputs/<folder> for each one above")


if __name__ == "__main__":
    main()
