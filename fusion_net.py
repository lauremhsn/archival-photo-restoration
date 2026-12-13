"""learned local fusion: w picks ddcolor's local colour (cast removed) vs ours per pixel, optional residual head."""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage import color

from condcolor.protocol import evaluate_dir, load_truth, split_ids
from fusion import ab_of, tonal

S = 256


def full_inputs(iid, base, donor):
    truth = load_truth(iid)
    lab = color.rgb2lab(truth)
    co, cd = ab_of(base, iid, truth.shape[:2]), ab_of(donor, iid, truth.shape[:2])
    L = lab[..., 0]
    cdp = tonal(co, L) + cd - tonal(cd, L)  # ddcolor's local colour on our tonal cast
    return lab, co, cdp


def small(x):
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()[None]
    return F.interpolate(t, size=(S, S), mode="area")[0].numpy().astype(np.float16)


def prep(a, path):
    z = {}
    for sp in ("train", "val", "test"):
        ids = split_ids(sp)
        L, co, cd, gt = [], [], [], []
        for k, iid in enumerate(ids, 1):
            lab, c_o, c_d = full_inputs(iid, a.base, a.donor)
            L.append(small(lab[..., :1])), co.append(small(c_o)), cd.append(small(c_d)), gt.append(small(lab[..., 1:]))
            if k % 50 == 0:
                print(f"{sp} {k}/{len(ids)}")
        z.update({f"{sp}_L": np.stack(L), f"{sp}_co": np.stack(co), f"{sp}_cd": np.stack(cd), f"{sp}_gt": np.stack(gt),
                  f"{sp}_ids": np.array(ids)})
        e = np.sqrt(((z[f"{sp}_co"].astype(np.float32) - z[f"{sp}_gt"]) ** 2).sum(1)).mean()
        print(f"{sp}: base dE at {S}px {e:.2f}")
    np.savez(path, **z)
    print(f"wrote {path}")


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(True))


class Net(nn.Module):
    def __init__(self, res, free_mean=False, ch=(32, 64, 128, 128)):
        super().__init__()
        self.res = res
        self.free_mean = free_mean
        self.down = nn.ModuleList([block(7 if i == 0 else ch[i - 1], c) for i, c in enumerate(ch)])
        self.up = nn.ModuleList([block(ch[i + 1] + ch[i], ch[i]) for i in range(len(ch) - 1)])
        self.head = nn.Conv2d(ch[0], 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.0)
        self.head.bias.data[0] = -4.0  # start at our output

    def forward(self, L, co, cd):
        x = torch.cat([L / 100, co / 110, cd / 110, (cd - co) / 110], 1)
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.up[i](torch.cat([F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear"), skips[i]], 1))
        o = self.head(x)
        w = torch.sigmoid(o[:, :1])
        r = 20 * torch.tanh(o[:, 1:]) if self.res else torch.zeros_like(o[:, 1:])
        if not self.free_mean:
            r = r - r.mean((2, 3), keepdim=True)  # no global shift
        return w, r


def combine(co, cd, w, r):
    return co + w * (cd - co) + r


def de_map(p, g):
    return torch.sqrt(((p - g) ** 2).sum(1) + 1e-6)


def weights(g, alpha):
    if alpha == 0:
        return torch.ones_like(g[:, 0])
    return 1 + alpha * torch.sqrt(((g - F.avg_pool2d(g, 15, 1, 7, count_include_pad=False)) ** 2).sum(1)) / 10


def batches(z, sp, dev):
    return [torch.from_numpy(z[f"{sp}_{k}"].astype(np.float32)).to(dev) for k in ("L", "co", "cd", "gt")]


@torch.no_grad()
def val_de(net, data, bs=16):
    tot = 0.0
    for i in range(0, len(data[0]), bs):
        L, co, cd, gt = (t[i:i + bs] for t in data)
        w, r = net(L, co, cd)
        tot += de_map(combine(co, cd, w, r), gt).mean((1, 2)).sum().item()
    return tot / len(data[0])


@torch.no_grad()
def predict(net, a, sp, out, dev):
    out.mkdir(parents=True, exist_ok=True)
    ws = []
    for iid in split_ids(sp):
        lab, co, cd = full_inputs(iid, a.base, a.donor)
        if a.no_donor:
            cd = co
        t = [torch.from_numpy(small(x).astype(np.float32))[None].to(dev) for x in (lab[..., :1], co, cd)]
        w, r = net(*t)
        hw = lab.shape[:2]
        w = F.interpolate(w, size=hw, mode="bilinear")[0].permute(1, 2, 0).cpu().numpy()
        r = F.interpolate(r, size=hw, mode="bilinear")[0].permute(1, 2, 0).cpu().numpy()
        ab = co + w * (cd - co) + r
        ws.append(w.mean())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rgb = np.clip(color.lab2rgb(np.concatenate([lab[..., :1], ab], 2)), 0, 1)
        Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / f"{iid}.png")
    s = evaluate_dir(out, sp)
    print(f"{out.name} [{sp}] dE_ab {s['delta_e_ab']:.2f}, mean w {np.mean(ws):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sig17ft_cast_best64")
    ap.add_argument("--donor", default="ddcolor_paper")
    ap.add_argument("--prep", action="store_true", help="build the cache and stop")
    ap.add_argument("--res", action="store_true", help="add the residual head")
    ap.add_argument("--alpha", type=float, default=0.0, help="extra weight on locally distinct colours")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--no-donor", action="store_true", help="residual only, no ddcolor input")
    ap.add_argument("--free-mean", action="store_true", help="let the residual move the global cast too")
    a = ap.parse_args()
    global S
    S = a.size
    cache = Path(f"cache/fusenet_{a.base}_{a.donor}_{S}.npz")
    if a.prep:
        cache.parent.mkdir(exist_ok=True)
        prep(a, cache)
        return

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"fusenet_{'res' if a.res else 'w'}" + (f"_a{a.alpha:g}" if a.alpha else "") + ("_nodonor" if a.no_donor else "") + ("_free" if a.free_mean else "") + a.tag
    ck = Path(f"checkpoints/{name}/best.pt")
    net = Net(a.res, a.free_mean).to(dev)
    if not a.test_only:
        z = np.load(cache)
        tr, va = batches(z, "train", dev), batches(z, "val", dev)
        if a.no_donor:
            tr[2], va[2] = tr[1], va[1]
        print(f"{name}: {len(tr[0])} train, {len(va[0])} val, epoch 0 val dE {val_de(net, va):.2f}")
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        best, bad = 1e9, 0
        ck.parent.mkdir(parents=True, exist_ok=True)
        for ep in range(1, a.epochs + 1):
            t0, tot = time.time(), 0.0
            net.train()
            perm = torch.randperm(len(tr[0]), device=dev)
            for i in range(0, len(perm), a.bs):
                L, co, cd, gt = (t[perm[i:i + a.bs]] for t in tr)
                if torch.rand(1).item() < 0.5:
                    L, co, cd, gt = (t.flip(-1) for t in (L, co, cd, gt))
                w, r = net(L, co, cd)
                wt = weights(gt, a.alpha)
                loss = (de_map(combine(co, cd, w, r), gt) * wt).sum() / wt.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(L)
            net.eval()
            v = val_de(net, va)
            print(f"epoch {ep} loss {tot / len(tr[0]):.3f} {time.time() - t0:.0f}s val dE {v:.2f}")
            if v < best - 1e-3:
                best, bad = v, 0
                torch.save(net.state_dict(), ck)
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"no val gain for {a.patience} epochs, stopping")
                    break
        print(f"best val dE {best:.2f}")
    net.load_state_dict(torch.load(ck, map_location=dev))
    net.eval()
    for sp in ("val", "test"):
        predict(net, a, sp, Path(f"outputs/{name}"), dev)


if __name__ == "__main__":
    main()
