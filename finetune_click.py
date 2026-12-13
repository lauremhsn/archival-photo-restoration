"""cast model + sparse local clicks. global cast stays a dense hint, clicks override it in small patches.
--mask adds a 5th input channel marking the clicks (zero-init, so it starts as the cast model)."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import baseline as b
from bits import kmeans
from condcolor import data
from condcolor.protocol import evaluate_dir, split_ids
from finetune_sig17 import FROZEN, HW, NO, YES, prep, set_mode
from local_pick import regions

KS = [2, 4, 8, 16, 32, 64]
LEVELS = KS + ["exact"]
NCLICK, PCLICK = [0, 1, 2, 5, 10, 20], [0.2, 0.2, 0.2, 0.2, 0.15, 0.05]
COUNTS = [1, 2, 5, 10]
POLICIES = ["rand", "err", "dist", "errq"]
EXCL = 16  # no two clicks closer than this (px at 256)


class Conv5(nn.Module):
    """first conv + a zero-init conv on the click mask"""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        self.extra = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
        nn.init.zeros_(self.extra.weight)
        self.lm = None

    def forward(self, x):
        y = self.conv(x)
        return y if self.lm is None else y + self.extra(self.lm)


def build(init, mask, unfreeze1, dev):
    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    if init != "pretrained":
        net.load_state_dict(torch.load(init, map_location=dev))
    if mask:
        net.model1[0] = Conv5(net.model1[0]).to(dev)
    for n_ in FROZEN:
        for q in getattr(net, n_).parameters():
            q.requires_grad = False
    if mask:
        net.model1[0].extra.weight.requires_grad = True
    if unfreeze1:
        for q in net.model1.parameters():
            q.requires_grad = True
    return net


def hints(n, globs, clicks, patch, dev):
    """globs: list of (2,) or None. clicks: list of [(y, x, ab), ...]. returns hint, mask, click mask"""
    h = torch.zeros(n, 2, HW, HW)
    m = torch.full((n, 1, HW, HW), NO)
    lm = torch.zeros(n, 1, HW, HW)
    for i in range(n):
        if globs[i] is not None:
            h[i] = torch.as_tensor(globs[i], dtype=torch.float32)[:, None, None]
            m[i] = YES
        for y, x, c in clicks[i]:
            h[i, :, y:y + patch, x:x + patch] = torch.as_tensor(c, dtype=torch.float32)[:, None, None]
            m[i, :, y:y + patch, x:x + patch] = YES
            lm[i, :, y:y + patch, x:x + patch] = 1.0
    return h.to(dev), m.to(dev), lm.to(dev)


def run(net, l, h, m, lm):
    if isinstance(net.model1[0], Conv5):
        net.model1[0].lm = lm
    return net(l, h, m)


def pooled(x):
    return F.avg_pool2d(x[None, None], 15, 1, 7, count_include_pad=False)[0, 0]


def patch_col(ab, y, x, patch):
    return ab[:, y:y + patch, x:x + patch].mean((1, 2)).cpu().numpy()


def quantise(c, pal):
    return pal[np.argmin(((pal - c) ** 2).sum(1))]


def pick(score, taken, patch):
    """argmax of a score map, away from earlier clicks and the border"""
    s = score.clone()
    s[HW - patch + 1:, :] = -1e9
    s[:, HW - patch + 1:] = -1e9
    for y, x, _ in taken:
        s[max(0, y - EXCL):y + EXCL, max(0, x - EXCL):x + EXCL] = -1e9
    k = int(s.argmax())
    return k // HW, k % HW


def train_clicks(ab, mean, n, rng, patch):
    """half uniform, half where the colour is far from the image's cast"""
    if n == 0:
        return []
    score = pooled(torch.sqrt(((ab - torch.as_tensor(mean, dtype=torch.float32)[:, None, None]) ** 2).sum(0)))
    p = score[:HW - patch + 1, :HW - patch + 1].flatten().numpy().astype(np.float64) + 1e-3
    p /= p.sum()
    side = HW - patch + 1
    out = []
    for _ in range(n):
        if rng.random() < 0.5:
            y, x = rng.integers(side), rng.integers(side)
        else:
            k = rng.choice(len(p), p=p)
            y, x = k // side, k % side
        out.append((int(y), int(x), patch_col(ab, y, x, patch)))
    return out


def click_seq(net, l1, ab1, g, policy, n, patch, pal, mean, seed, dev):
    """yields (count, pred) after each click for one image"""
    clicks = []
    rng = np.random.default_rng(seed)
    dist = pooled(torch.sqrt(((ab1[0].cpu() - torch.as_tensor(mean, dtype=torch.float32)[:, None, None]) ** 2).sum(0)))
    pred = None
    for t in range(1, n + 1):
        if policy == "rand":
            side = HW - patch + 1
            y, x = int(rng.integers(side)), int(rng.integers(side))
        elif policy == "dist":
            y, x = pick(dist, clicks, patch)
        else:
            if pred is None:
                h, m, lm = hints(1, [g], [clicks], patch, dev)
                pred = run(net, l1, h, m, lm)
            y, x = pick(pooled(torch.sqrt(((pred - ab1) ** 2).sum(1))[0].cpu()), clicks, patch)
        c = patch_col(ab1[0], y, x, patch)
        clicks.append((y, x, quantise(c, pal) if policy == "errq" else c))
        h, m, lm = hints(1, [g], [clicks], patch, dev)
        pred = run(net, l1, h, m, lm)
        yield t, pred


@torch.no_grad()
def val_de(net, va, books, pal, mean, patch, dev):
    set_mode(net, False)
    out = {"none": [], "k64": [], "k64_err2": [], "k64_err5": []}
    for x in va:
        l1, ab1 = x[1][None].to(dev), x[2][None].to(dev)
        de = lambda p: torch.sqrt(((p - ab1) ** 2).sum(1)).mean().item()
        h, m, lm = hints(1, [None], [[]], patch, dev)
        out["none"].append(de(run(net, l1, h, m, lm)))
        g = quantise(mean[x[3]], books[64])
        h, m, lm = hints(1, [g], [[]], patch, dev)
        out["k64"].append(de(run(net, l1, h, m, lm)))
        for t, p in click_seq(net, l1, ab1, g, "err", 5, patch, pal, mean[x[3]], 0, dev):
            if t in (2, 5):
                out[f"k64_err{t}"].append(de(p))
    return {k: float(np.mean(v)) for k, v in out.items()}


def save(pred, l_orig, path):
    rgb = np.clip(b.colorizers.postprocess_tens(l_orig, pred.cpu()), 0, 1)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(path)


@torch.no_grad()
def predict(net, name, books, pal, mean, patch, dev, policies, counts, best_k):
    set_mode(net, False)
    test = split_ids("test")
    dirs = {"n0": Path(f"outputs/{name}_n0")}
    dirs.update({f"{p}_n{c}": Path(f"outputs/{name}_{p}_n{c}") for p in policies for c in counts})
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for k, iid in enumerate(test, 1):
        l_orig, l_rs, ab = prep(iid)
        l1, ab1 = l_rs[None].to(dev), ab[None].to(dev)
        if best_k:
            cw, err = books[best_k], []
            for ch in np.array_split(cw, max(1, len(cw) // 8)):
                h, m, lm = hints(len(ch), list(ch), [[] for _ in ch], patch, dev)
                err += torch.sqrt(((run(net, l1.expand(len(ch), -1, -1, -1), h, m, lm) - ab1) ** 2).sum(1)).mean((1, 2)).tolist()
            g = cw[int(np.argmin(err))]
        else:
            g = None
        h, m, lm = hints(1, [g], [[]], patch, dev)
        save(run(net, l1, h, m, lm), l_orig, dirs["n0"] / f"{iid}.png")
        for p in policies:
            for t, pred in click_seq(net, l1, ab1, g, p, max(counts), patch, pal, mean[iid], k, dev):
                if t in counts:
                    save(pred, l_orig, dirs[f"{p}_n{t}"] / f"{iid}.png")
        if k % 10 == 0:
            print(f"{k}/{len(test)}")
    res = {c: evaluate_dir(d)["delta_e_ab"] for c, d in dirs.items()}
    print(f"\ntest dE_ab, {name} (global {'best of ' + str(best_k) if best_k else 'none'}), exact click colours unless q:")
    print(f"0 clicks: {res['n0']:.2f}")
    for p in policies:
        print(f"{p}: " + " ".join(f"{c} clicks {res[f'{p}_n{c}']:.2f}" for c in counts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/sig17ft_cast/best.pt")
    ap.add_argument("--mask", action="store_true", help="extra input channel marking clicks")
    ap.add_argument("--unfreeze1", action="store_true", help="let model1 train too")
    ap.add_argument("--hint-loss", type=float, default=0.0)
    ap.add_argument("--region-loss", type=float, default=0.0, help="extra loss over the grey slic region around each click")
    ap.add_argument("--segs", type=int, default=64)
    ap.add_argument("--patch", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-4, help="click-mask weights and model1 if unfrozen")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.15, help="share with no global hint")
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--probe", action="store_true", help="pretrained sig17, no global, err clicks 1 and 5")
    ap.add_argument("--seed", type=int, default=693)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    mean = {r["id"]: np.array([float(r["a_mean"]), float(r["b_mean"])]) for r in rows}
    train_means = np.array([mean[r["id"]] for r in rows if r["split"] == "train"])
    books = {k: kmeans(train_means, k) for k in KS}
    train_ids = split_ids("train")
    pal_ids = train_ids[::6]
    pal_px = np.concatenate([prep(i)[2][:, ::8, ::8].reshape(2, -1).T.numpy() for i in pal_ids])
    pal = kmeans(pal_px.astype(np.float64), 64)  # 64-colour local palette for quantised clicks

    if a.probe:
        net = build("pretrained", False, False, dev)
        predict(net, "sig17pre_probe", books, pal, mean, a.patch, dev, ["err"], [1, 5], 0)
        return

    name = "sig17click" + ("_mask" if a.mask else "") + ("_u1" if a.unfreeze1 else "") + (f"_hl{a.hint_loss:g}" if a.hint_loss else "") \
        + (f"_rl{a.region_loss:g}" if a.region_loss else "") + (f"_p{a.patch}" if a.patch != 3 else "")
    ck = Path(f"checkpoints/{name}")
    ck.mkdir(parents=True, exist_ok=True)
    net = build(a.init, a.mask, a.unfreeze1, dev)
    if not a.test_only:
        print(f"loading {len(train_ids)} train + val")
        tr = [(*prep(i), i) for i in train_ids]
        va = [(*prep(i), i) for i in split_ids("val")]
        segs = {x[3]: torch.from_numpy(regions(x[1][0].numpy().astype(np.float32), a.segs).astype(np.int64)) for x in tr} if a.region_loss else {}
        new = [q for n_, q in net.named_parameters() if q.requires_grad and ("extra" in n_ or n_.startswith("model1."))]
        rest = [q for n_, q in net.named_parameters() if q.requires_grad and not ("extra" in n_ or n_.startswith("model1."))]
        opt = torch.optim.Adam([{"params": rest, "lr": a.lr}, {"params": new, "lr": a.lr_new}])
        v = val_de(net, va, books, pal, mean, a.patch, dev)
        print("epoch 0 (cast model) val dE " + " ".join(f"{c} {x:.2f}" for c, x in v.items()))
        best, bad = (v["k64"] + v["k64_err5"]) / 2, 0
        torch.save(net.state_dict(), ck / "best.pt")
        for ep in range(1, a.epochs + 1):
            t0 = time.time()
            set_mode(net, True)
            order = rng.permutation(len(tr))
            losses = []
            for j in range(0, len(order), a.bs):
                batch = [tr[k] for k in order[j:j + a.bs]]
                l = torch.stack([x[1] for x in batch])
                ab = torch.stack([x[2] for x in batch])
                flip = rng.random() < 0.5
                if flip:
                    l, ab = l.flip(-1), ab.flip(-1)
                globs, clicks = [], []
                for x, abi in zip(batch, ab):
                    lv = None if rng.random() < a.drop else LEVELS[rng.integers(len(LEVELS))]
                    mu = mean[x[3]]
                    globs.append(None if lv is None else (mu if lv == "exact" else quantise(mu, books[lv])))
                    clicks.append(train_clicks(abi, mu, int(rng.choice(NCLICK, p=PCLICK)), rng, a.patch))
                h, m, lm = hints(len(batch), globs, clicks, a.patch, dev)
                pred = run(net, l.to(dev), h, m, lm)
                abd = ab.to(dev)
                loss = F.smooth_l1_loss(pred / 110.0, abd / 110.0)
                if a.region_loss and sum(len(c) for c in clicks):
                    rm = torch.zeros(len(batch), 1, HW, HW)
                    for i, (x, cl) in enumerate(zip(batch, clicks)):
                        sg = segs[x[3]].flip(-1) if flip else segs[x[3]]
                        for y, x_, _ in cl:
                            rm[i, 0] += (sg == sg[y + a.patch // 2, x_ + a.patch // 2]).float()
                    rm = rm.clamp(max=1).to(dev)
                    loss = loss + a.region_loss * (F.smooth_l1_loss(pred / 110.0, abd / 110.0, reduction='none') * rm).sum() / (2 * rm.sum())
                if a.hint_loss and lm.sum() > 0:
                    loss = loss + a.hint_loss * ((pred - h).abs() * lm).sum() / (2 * lm.sum() * 110.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            v = val_de(net, va, books, pal, mean, a.patch, dev)
            score = (v["k64"] + v["k64_err5"]) / 2  # no-hint val is too noisy to pick epochs
            print(f"epoch {ep} loss {np.mean(losses):.4f} {time.time() - t0:.0f}s val dE "
                  + " ".join(f"{c} {x:.2f}" for c, x in v.items()) + f" avg {score:.2f}")
            if score < best:
                best, bad = score, 0
                torch.save(net.state_dict(), ck / "best.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"no val gain for {a.patience} epochs, stopping")
                    break
        print(f"best val avg {best:.2f}")
    net.load_state_dict(torch.load(ck / "best.pt", map_location=dev))
    predict(net, name, books, pal, mean, a.patch, dev, POLICIES, COUNTS, 64)


if __name__ == "__main__":
    main()
