"""learned code: encoder squeezes the colour original into b bits, decoder makes a coarse hint, sig17 renders.
test: encoder's code, best of all 2^b renders, random code."""
import argparse
import csv
import itertools
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage import color

import baseline as b
from condcolor.protocol import evaluate_dir, split_ids
from finetune_sig17 import FROZEN, HW, YES, prep, set_mode


class Coder(nn.Module):
    def __init__(self, bits, grid=4):
        super().__init__()
        self.bits, self.grid = bits, grid
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, bits))
        self.dec = nn.Sequential(nn.Linear(bits, 128), nn.ReLU(), nn.Linear(128, 2 * grid * grid))
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def encode(self, l, ab, p_hard=1.0):
        z = self.enc(F.avg_pool2d(torch.cat([l / 100.0, ab / 110.0], 1), 4))
        soft = torch.tanh(z)
        hard = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
        st = soft + (hard - soft).detach()  # straight-through
        if p_hard >= 1:
            return st
        m = (torch.rand_like(z) < p_hard).float()  # soft early, hard later
        return m * st + (1 - m) * soft

    def hint(self, code):
        g = self.dec(code).view(-1, 2, self.grid, self.grid) * 110.0
        return F.interpolate(g, size=(HW, HW), mode="bilinear", align_corners=False)


def run(net, coder, l, code):
    h = coder.hint(code)
    return net(l, h, torch.full((l.shape[0], 1, HW, HW), YES, device=l.device))


def val_de(net, coder, items, dev):
    set_mode(net, False)
    coder.eval()
    out, codes = [], []
    with torch.no_grad():
        for j in range(0, len(items), 16):
            batch = items[j:j + 16]
            l = torch.stack([x[1] for x in batch]).to(dev)
            ab = torch.stack([x[2] for x in batch]).to(dev)
            code = coder.encode(l, ab)
            pred = run(net, coder, l, code)
            out += torch.sqrt(((pred - ab) ** 2).sum(1)).mean((1, 2)).tolist()
            codes.append(code.cpu())
    codes = torch.cat(codes)
    return float(np.mean(out)), (codes > 0).float().mean(0).tolist(), len({tuple(c.tolist()) for c in codes})


def to_rgb(l, ab):
    lab = np.concatenate([l.cpu().numpy().transpose(1, 2, 0), ab.cpu().numpy().transpose(1, 2, 0)], 2)
    return (np.clip(color.lab2rgb(lab), 0, 1) * 255).round().astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bits", type=int, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--coder-lr", type=float, default=1e-4)
    p.add_argument("--init", help="start siggraph17 from these weights, e.g. checkpoints/sig17ft_cast/best.pt")
    p.add_argument("--tag", default="")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--balance", type=float, default=0.01, help="keeps each bit near 50/50 so codes dont collapse")
    p.add_argument("--anneal", type=float, default=0.5, help="share of epochs before codes are fully hard")
    p.add_argument("--test-only", action="store_true", help="skip training, load best.pt")
    p.add_argument("--seed", type=int, default=693)
    args = p.parse_args()
    name = f"sig17code_b{args.bits}{args.tag}"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train_ids, val_ids = split_ids("train"), split_ids("val")
    print(f"{args.bits} bits. loading {len(train_ids)} train + {len(val_ids)} val")
    tr = [(*prep(i), i) for i in train_ids]
    va = [(*prep(i), i) for i in val_ids]

    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev))
    for n_ in FROZEN:
        for q in getattr(net, n_).parameters():
            q.requires_grad = False
    coder = Coder(args.bits).to(dev)
    opt = torch.optim.Adam([{"params": [q for q in net.parameters() if q.requires_grad], "lr": args.lr},
                            {"params": coder.parameters(), "lr": args.coder_lr}])
    ck = Path(f"checkpoints/{name}")
    ck.mkdir(parents=True, exist_ok=True)

    best, bad = float("inf"), 0
    for ep in range(1, 1 if args.test_only else args.epochs + 1):
        t0 = time.time()
        set_mode(net, True)
        coder.train()
        order = rng.permutation(len(tr))
        losses = []
        for j in range(0, len(order), args.bs):
            batch = [tr[k] for k in order[j:j + args.bs]]
            l = torch.stack([x[1] for x in batch])
            ab = torch.stack([x[2] for x in batch])
            if rng.random() < 0.5:
                l, ab = l.flip(-1), ab.flip(-1)
            l, ab = l.to(dev), ab.to(dev)
            code = coder.encode(l, ab, min(1.0, ep / (args.epochs * args.anneal)))
            pred = run(net, coder, l, code)
            loss = F.smooth_l1_loss(pred / 110.0, ab / 110.0) + args.balance * (code.mean(0) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        v, balance, used = val_de(net, coder, va, dev)
        print(f"epoch {ep} loss {np.mean(losses):.4f} {time.time() - t0:.0f}s val dE {v:.2f} "
              f"codes used {used}/{2 ** args.bits} bit balance {' '.join(f'{x:.2f}' for x in balance)}")
        if v < best:
            best, bad = v, 0
            torch.save({"net": net.state_dict(), "coder": coder.state_dict()}, ck / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"no val gain for {args.patience} epochs, stopping")
                break

    print(f"best val dE {best:.2f}, predicting test")
    c = torch.load(ck / "best.pt", map_location=dev)
    net.load_state_dict(c["net"])
    coder.load_state_dict(c["coder"])
    set_mode(net, False)
    coder.eval()
    test = split_ids("test")
    allc = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=args.bits)), device=dev)
    outs = {k: Path(f"outputs/{name}_{k}") for k in ("enc", "best", "rand")}
    for d in outs.values():
        d.mkdir(parents=True, exist_ok=True)
    grid_rows, picks = [], []
    with torch.no_grad():
        for n_, iid in enumerate(test):
            l_orig, l_rs, ab = prep(iid)
            l1, ab1 = l_rs[None].to(dev), ab[None].to(dev)
            err = torch.cat([torch.sqrt(((run(net, coder, l1.expand(len(ch), -1, -1, -1), ch) - ab1) ** 2).sum(1)).mean((1, 2))
                             for ch in allc.split(8)])
            bestpred = run(net, coder, l1, allc[err.argmin()][None])
            enc = torch.where(coder.encode(l1, ab1) > 0, 1.0, -1.0)
            g = np.random.default_rng(zlib.crc32(iid.encode()))
            rand = allc[g.integers(len(allc))][None]
            picks.append((int(err.argmin()), int(((allc == enc).all(1)).nonzero()[0])))
            for k, pr in (("enc", run(net, coder, l1, enc)), ("best", bestpred), ("rand", run(net, coder, l1, rand))):
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, pr.cpu()), 0, 1)
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(outs[k] / f"{iid}.png")
            if args.bits <= 4 and n_ < 4:
                tiles = [to_rgb(l_rs, run(net, coder, l1, c[None])[0]) for c in allc] + [to_rgb(l_rs, ab)]
                grid_rows.append(np.concatenate(tiles, 1))
    if grid_rows:
        Path("figures").mkdir(exist_ok=True)
        Image.fromarray(np.concatenate(grid_rows, 0)).save(f"figures/{name}_candidates.png")
        print(f"wrote figures/{name}_candidates.png (every code, then the truth)")
    same = np.mean([a == e for a, e in picks])
    print(f"encoder's code is also the best render on {100 * same:.0f}% of test images, "
          f"{len({e for _, e in picks})}/{len(allc)} codes used by the encoder")

    summary = {k: evaluate_dir(d)["delta_e_ab"] for k, d in outs.items()}
    print(f"\n{args.bits} bits, test dE_ab:")
    for k, v in summary.items():
        print(f"{k}: {v:.2f}")
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{name}_picks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "best_code", "enc_code"])
        for iid, (a, e) in zip(test, picks):
            w.writerow([iid, a, e])


if __name__ == "__main__":
    main()
