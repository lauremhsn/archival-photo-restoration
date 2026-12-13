"""multiple-choice learning: a head proposes K hints from the grey, only the closest render counts.
starts from the cast model and its K codewords."""
import argparse
import csv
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
from bits import kmeans
from condcolor import data
from condcolor.protocol import evaluate_dir, split_ids
from finetune_sig17 import FROZEN, HW, YES, prep, set_mode


class Proposals(nn.Module):
    def __init__(self, k, init, grid=4, fixed=False):
        super().__init__()
        self.k, self.grid, self.fixed = k, grid, fixed
        start = torch.tensor(init, dtype=torch.float32) / 110.0  # (k, 2)
        if fixed:
            self.maps = nn.Parameter(start[:, :, None, None].repeat(1, 1, grid, grid))
            return
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(grid))
        self.out = nn.Conv2d(128, 2 * k, 1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(start.reshape(-1))

    def forward(self, l):
        n = l.shape[0]
        if self.fixed:
            g = self.maps[None].expand(n, -1, -1, -1, -1)
        else:
            g = self.out(self.body(F.avg_pool2d(l / 100.0, 4))).view(n, self.k, 2, self.grid, self.grid)
        g = F.interpolate(g.reshape(n * self.k, 2, self.grid, self.grid) * 110.0, size=(HW, HW),
                          mode="bilinear", align_corners=False)
        return g  # (n*k, 2, HW, HW)


def render_all(net, prop, l):
    n, k = l.shape[0], prop.k
    h = prop(l)
    lk = l[:, None].expand(-1, k, -1, -1, -1).reshape(n * k, *l.shape[1:])
    pred = net(lk, h, torch.full((n * k, 1, HW, HW), YES, device=l.device))
    return pred.view(n, k, 2, HW, HW)


def val_de(net, prop, items, dev):
    set_mode(net, False)
    prop.eval()
    out, wins = [], np.zeros(prop.k, int)
    with torch.no_grad():
        for j in range(len(items)):
            batch = items[j:j + 1]
            l = torch.stack([x[1] for x in batch]).to(dev)
            ab = torch.stack([x[2] for x in batch]).to(dev)
            e = torch.sqrt(((render_all(net, prop, l) - ab[:, None]) ** 2).sum(2)).mean((2, 3))
            out += e.min(1).values.tolist()
            wins += np.bincount(e.argmin(1).cpu().numpy(), minlength=prop.k)
    return float(np.mean(out)), wins


def to_rgb(l, ab):
    lab = np.concatenate([l.cpu().numpy().transpose(1, 2, 0), ab.cpu().numpy().transpose(1, 2, 0)], 2)
    return (np.clip(color.lab2rgb(lab), 0, 1) * 255).round().astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--fixed", action="store_true", help="same K hints for every photo (ablation)")
    p.add_argument("--init", default="checkpoints/sig17ft_cast/best.pt")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--eps", type=float, default=0.05, help="share of the loss given to the losing renders")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--test-only", action="store_true")
    p.add_argument("--seed", type=int, default=693)
    args = p.parse_args()
    name = f"sig17mcl_k{args.k}{'_fixed' if args.fixed else ''}"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    train_means = np.array([[float(r["a_mean"]), float(r["b_mean"])] for r in rows if r["split"] == "train"])
    prop = Proposals(args.k, kmeans(train_means, args.k), fixed=args.fixed).to(dev)
    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    net.load_state_dict(torch.load(args.init, map_location=dev))
    for n_ in FROZEN:
        for q in getattr(net, n_).parameters():
            q.requires_grad = False
    ck = Path(f"checkpoints/{name}")
    ck.mkdir(parents=True, exist_ok=True)

    if not args.test_only:
        train_ids, val_ids = split_ids("train"), split_ids("val")
        print(f"K={args.k}{' fixed' if args.fixed else ''}. loading {len(train_ids)} train + {len(val_ids)} val")
        tr = [(*prep(i), i) for i in train_ids]
        va = [(*prep(i), i) for i in val_ids]
        opt = torch.optim.Adam([{"params": [q for q in net.parameters() if q.requires_grad], "lr": args.lr},
                                {"params": prop.parameters(), "lr": args.head_lr}])
        v, wins = val_de(net, prop, va, dev)
        print(f"epoch 0 (cast codewords) val best-of-{args.k} dE {v:.2f} wins {' '.join(map(str, wins))}")
        best, bad = v, 0
        torch.save({"net": net.state_dict(), "prop": prop.state_dict()}, ck / "best.pt")
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            set_mode(net, True)
            prop.train()
            order = rng.permutation(len(tr))
            losses = []
            for j in range(0, len(order), args.bs):
                batch = [tr[k] for k in order[j:j + args.bs]]
                l = torch.stack([x[1] for x in batch])
                ab = torch.stack([x[2] for x in batch])
                if rng.random() < 0.5:
                    l, ab = l.flip(-1), ab.flip(-1)
                l, ab = l.to(dev), ab.to(dev)
                per = F.smooth_l1_loss(render_all(net, prop, l) / 110.0, ab[:, None].expand(-1, args.k, -1, -1, -1) / 110.0,
                                       reduction="none").mean((2, 3, 4))  # (n, k)
                win = per.min(1).values
                loss = ((1 - args.eps) * win + args.eps * (per.sum(1) - win) / max(1, args.k - 1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            v, wins = val_de(net, prop, va, dev)
            print(f"epoch {ep} loss {np.mean(losses):.4f} {time.time() - t0:.0f}s val best-of-{args.k} dE {v:.2f} "
                  f"wins {' '.join(map(str, wins))}")
            if v < best:
                best, bad = v, 0
                torch.save({"net": net.state_dict(), "prop": prop.state_dict()}, ck / "best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"no val gain for {args.patience} epochs, stopping")
                    break
        print(f"best val {best:.2f}, predicting test")

    c = torch.load(ck / "best.pt", map_location=dev)
    net.load_state_dict(c["net"])
    prop.load_state_dict(c["prop"])
    set_mode(net, False)
    prop.eval()
    test = split_ids("test")
    outs = {s: Path(f"outputs/{name}_{s}") for s in ("best", "rand")}
    for d in outs.values():
        d.mkdir(parents=True, exist_ok=True)
    wins, grid_rows = np.zeros(args.k, int), []
    with torch.no_grad():
        for n_, iid in enumerate(test):
            l_orig, l_rs, ab = prep(iid)
            preds = render_all(net, prop, l_rs[None].to(dev))[0]
            e = torch.sqrt(((preds - ab[None].to(dev)) ** 2).sum(1)).mean((1, 2))
            wins[int(e.argmin())] += 1
            r = np.random.default_rng(zlib.crc32(iid.encode())).integers(args.k)
            for s, i in (("best", int(e.argmin())), ("rand", int(r))):
                rgb = np.clip(b.colorizers.postprocess_tens(l_orig, preds[i][None].cpu()), 0, 1)
                Image.fromarray((rgb * 255).round().astype(np.uint8)).save(outs[s] / f"{iid}.png")
            if args.k <= 16 and n_ < 4:
                grid_rows.append(np.concatenate([to_rgb(l_rs, pr) for pr in preds] + [to_rgb(l_rs, ab)], 1))
    if grid_rows:
        Path("figures").mkdir(exist_ok=True)
        Image.fromarray(np.concatenate(grid_rows, 0)).save(f"figures/{name}_candidates.png")
        print(f"wrote figures/{name}_candidates.png (every proposal, then the truth)")
    print(f"test wins per proposal: {' '.join(map(str, wins))}")
    summary = {s: evaluate_dir(d)["delta_e_ab"] for s, d in outs.items()}
    print(f"\nK={args.k}{' fixed' if args.fixed else ''}, test dE_ab:")
    for s, v in summary.items():
        print(f"{s}: {v:.2f}")


if __name__ == "__main__":
    main()
