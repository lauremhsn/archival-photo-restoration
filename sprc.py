"""semantic probabilistic residual colourisation: frozen resnet18 on the grey + residual head (regression or classification) on top of the cast model."""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from skimage import color

from condcolor.protocol import evaluate_dir, load_truth, split_ids
from fusion import ab_of

CACHE = "cache/fusenet_sig17ft_cast_best64_ddcolor_paper_256.npz"
R = 128  # head resolution
TS = [1.0, 0.75, 0.5, 0.38, 0.2, 0.1]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def kmeans(x, k, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean(0)
    return c


def centred(r):
    return r - r.mean((2, 3), keepdim=True)


def load_split(z, sp, dev):
    t = {k: torch.from_numpy(z[f"{sp}_{k}"].astype(np.float32)) for k in ("L", "co", "gt")}
    return {k: v.to(dev) for k, v in t.items()}


def down(x):
    return F.interpolate(x, size=(R, R), mode="area")


def codebook(tr, k, path):
    """k-means on centred train residuals at head res, plus an explicit zero bin"""
    r = centred(down(tr["gt"] - tr["co"])).permute(0, 2, 3, 1).reshape(-1, 2).cpu().numpy()
    rng = np.random.default_rng(0)
    s = r[rng.choice(len(r), min(200000, len(r)), replace=False)]
    c = np.concatenate([np.zeros((1, 2)), kmeans(s.astype(np.float64), k - 1)]).astype(np.float32)
    a = ((r[::7, None] - c[None]) ** 2).sum(-1).argmin(1)
    f = np.bincount(a, minlength=k) / len(a)
    json.dump({"codes": c.tolist(), "freq": f.tolist()}, open(path, "w"))
    q = c[((r[::7, None] - c[None]) ** 2).sum(-1).argmin(1)]
    print(f"residual |r| median {np.median(np.linalg.norm(r, axis=1)):.2f}, 90% {np.percentile(np.linalg.norm(r, axis=1), 90):.2f}")
    print(f"codebook {k} bins, zero bin holds {100 * f[0]:.0f}% of train pixels, mean quantisation err {np.linalg.norm(r[::7] - q, axis=1).mean():.2f}")
    return c, f


def ceiling(d, codes, dev):
    """val dE: base, base + exact centred residual, base + quantised centred residual"""
    co, gt = down(d["co"]), down(d["gt"])
    r = centred(gt - co)
    q = codes[torch.cdist(r.permute(0, 2, 3, 1).reshape(-1, 2), codes).argmin(1)].reshape(r.shape[0], R, R, 2).permute(0, 3, 1, 2)
    de = lambda p: torch.sqrt(((p - gt) ** 2).sum(1) + 1e-6).mean().item()
    print(f"val at {R}px: base {de(co):.2f}, + exact local residual {de(co + r):.2f}, + quantised {de(co + q):.2f}")


class Net(nn.Module):
    def __init__(self, head, k, encoder):
        super().__init__()
        rn = torchvision.models.resnet18(weights="IMAGENET1K_V1" if encoder == "resnet18" else None)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool)
        self.enc = nn.ModuleList([rn.layer1, rn.layer2, rn.layer3, rn.layer4])
        self.frozen = encoder == "resnet18"
        if self.frozen:
            for p in list(self.stem.parameters()) + list(self.enc.parameters()):
                p.requires_grad = False
        cb = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(True))
        self.local = cb(3, 32)  # L + base ab at head res
        self.up = nn.ModuleList([cb(512 + 256, 256), cb(256 + 128, 128), cb(128 + 64, 64), cb(64 + 32, 64)])
        self.head_type = head
        self.out = nn.Conv2d(64, 2 if head == "reg" else k, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.stem.eval(), self.enc.eval()
        return self

    def forward(self, L, co):
        g = (L / 100).repeat(1, 3, 1, 1)
        x = self.stem((g - MEAN.to(g)) / STD.to(g))
        feats = []
        for e in self.enc:
            x = e(x)
            feats.append(x)
        loc = self.local(torch.cat([down(L) / 100, down(co) / 110], 1))
        x = feats[3]
        for blk, skip in zip(self.up, [feats[2], feats[1], feats[0], loc]):
            x = blk(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear"), skip], 1))
        o = self.out(x)
        return centred(20 * torch.tanh(o)) if self.head_type == "reg" else o


def soft_targets(r, codes, sigma=5.0, nn_=5):
    """zhang-style soft encoding over the nearest codewords"""
    b, _, h, w = r.shape
    d = torch.cdist(r.permute(0, 2, 3, 1).reshape(-1, 2), codes)
    v, i = d.topk(nn_, largest=False)
    wts = torch.exp(-v ** 2 / (2 * sigma ** 2))
    q = torch.zeros(d.shape, device=r.device).scatter_(1, i, wts / wts.sum(1, keepdim=True))
    return q.reshape(b, h, w, -1).permute(0, 3, 1, 2), i[:, 0].reshape(b, h, w)


def decode(logits, codes, how, T=1.0):
    p = F.softmax(logits / T, 1) if how != "mode" else None
    if how == "mode":
        r = codes[logits.argmax(1)].permute(0, 3, 1, 2)
    elif how == "mean":
        r = torch.einsum("bkhw,kc->bchw", p, codes)
    else:  # geometric median, weiszfeld
        r = torch.einsum("bkhw,kc->bchw", p, codes)
        for _ in range(10):
            dist = torch.sqrt(((r[:, None] - codes.view(1, -1, 2, 1, 1)) ** 2).sum(2) + 1e-6)
            wk = p / dist
            r = torch.einsum("bkhw,kc->bchw", wk, codes) / wk.sum(1, keepdim=True)
    return centred(r)


def decoders(head):
    if head == "reg":
        return [("reg", None, None)]
    return [("median", "median", 1.0)] + [(f"t{t:g}".replace(".", ""), "mean", t) for t in TS] + [("mode", "mode", 1.0)]


@torch.no_grad()
def val_de(net, d, codes, head, bs=16):
    tot = 0.0
    for i in range(0, len(d["L"]), bs):
        L, co, gt = d["L"][i:i + bs], d["co"][i:i + bs], d["gt"][i:i + bs]
        o = net(L, co)
        r = o if head == "reg" else decode(o, codes, "median")
        tot += torch.sqrt(((down(co) + r - down(gt)) ** 2).sum(1) + 1e-6).mean((1, 2)).sum().item()
    return tot / len(d["L"])


@torch.no_grad()
def predict(net, a, codes, sp, name, dev):
    decs = decoders(a.head)
    outs = {n: Path(f"outputs/{name}{'' if n == 'reg' else '_' + n}{a.apply_tag}") for n, _, _ in decs}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    for iid in split_ids(sp):
        truth = load_truth(iid)
        lab = color.rgb2lab(truth)
        co = ab_of(a.apply_base or a.base, iid, truth.shape[:2])
        small = lambda x: F.interpolate(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()[None], size=(256, 256), mode="area").to(dev)
        o = net(small(lab[..., :1]), small(co))
        for n, how, T in decs:
            r = o if how is None else decode(o, codes, how, T)
            r = F.interpolate(r, size=truth.shape[:2], mode="bilinear")[0].permute(1, 2, 0).cpu().numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rgb = np.clip(color.lab2rgb(np.concatenate([lab[..., :1], co + r], 2)), 0, 1)
            Image.fromarray((rgb * 255).round().astype(np.uint8)).save(outs[n] / f"{iid}.png")
    print(f"\n{sp} dE_ab ({name}{a.apply_tag}):")
    res = {n: evaluate_dir(o, sp) for n, o in outs.items()}
    for n in outs:
        print(f"{n}: {res[n]['delta_e_ab']:.2f} ({100 * res[n]['sat']:.0f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="cls", choices=["reg", "cls"])
    ap.add_argument("--encoder", default="resnet18", choices=["resnet18", "scratch"])
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--rebal", type=float, default=0.5, help="zhang lambda, 1 = no rebalancing")
    ap.add_argument("--base", default="sig17ft_cast_best64")
    ap.add_argument("--apply-base", default="", help="test-only: run the trained net on another base")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test-only", action="store_true")
    a = ap.parse_args()
    a.apply_tag = f"_on_{a.apply_base}" if a.apply_base else ""

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"sprc_{a.head}_{a.encoder}" + (f"_k{a.k}_rb{a.rebal:g}" if a.head == "cls" else "") + a.tag
    ckd = Path(f"checkpoints/{name}")
    ckd.mkdir(parents=True, exist_ok=True)
    z = None if a.test_only else np.load(CACHE)
    if a.head == "cls" and not a.test_only:
        tr0 = load_split(z, "train", "cpu")
        codes_np, freq = codebook(tr0, a.k, ckd / "codebook.json")
        del tr0
    elif a.head == "cls":
        cb = json.load(open(ckd / "codebook.json"))
        codes_np, freq = np.array(cb["codes"], np.float32), np.array(cb["freq"])
    else:
        codes_np, freq = np.zeros((1, 2), np.float32), np.ones(1)
    codes = torch.from_numpy(codes_np).to(dev)
    wcls = 1 / ((1 - a.rebal) * freq + a.rebal / len(freq))
    wcls = torch.from_numpy((wcls / (wcls * freq).sum()).astype(np.float32)).to(dev)

    net = Net(a.head, a.k, a.encoder).to(dev)
    if not a.test_only:
        tr, va = load_split(z, "train", dev), load_split(z, "val", dev)
        if a.head == "cls":
            ceiling(va, codes, dev)
        net.eval()
        print(f"{name}: {len(tr['L'])} train, epoch 0 val dE {val_de(net, va, codes, a.head):.2f}")
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=a.lr)
        best, bad = 1e9, 0
        for ep in range(1, a.epochs + 1):
            t0, tot = time.time(), 0.0
            net.train()
            perm = torch.randperm(len(tr["L"]), device=dev)
            for i in range(0, len(perm), a.bs):
                L, co, gt = (tr[k][perm[i:i + a.bs]] for k in ("L", "co", "gt"))
                if torch.rand(1).item() < 0.5:
                    L, co, gt = L.flip(-1), co.flip(-1), gt.flip(-1)
                o = net(L, co)
                if a.head == "reg":
                    loss = torch.sqrt(((down(co) + o - down(gt)) ** 2).sum(1) + 1e-6).mean()
                else:
                    q, hard = soft_targets(centred(down(gt - co)), codes)
                    ce = -(q * F.log_softmax(o, 1)).sum(1)
                    loss = (ce * wcls[hard]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(L)
            net.eval()
            v = val_de(net, va, codes, a.head)
            print(f"epoch {ep} loss {tot / len(tr['L']):.3f} {time.time() - t0:.0f}s val dE {v:.2f}")
            if v < best - 1e-3:
                best, bad = v, 0
                torch.save(net.state_dict(), ckd / "best.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"no val gain for {a.patience} epochs, stopping")
                    break
        print(f"best val dE {best:.2f}")
    net.load_state_dict(torch.load(ckd / "best.pt", map_location=dev))
    net.eval()
    for sp in (["test"] if a.apply_base else ["val", "test"]):
        predict(net, a, codes, sp, name, dev)


if __name__ == "__main__":
    main()
