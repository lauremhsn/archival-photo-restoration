"""efficiency of our pipeline pieces: params, latency, peak vram, power and energy, next to test dE_ab.
same measuring style as condcolor/efficiency.py (nvidia-smi power while each piece runs)."""
import csv
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import color

import baseline as b
from bits import kmeans
from condcolor import data
from condcolor.efficiency import PowerLog, sync
from condcolor.protocol import load_truth, split_ids
from finetune_cast import hints
from finetune_sig17 import FROZEN, set_mode
from fusion_net import Net
from region_edit2 import guided

N = 20  # test photos timed per piece
SECS = 10  # forward-only loop length, so the power sampler sees a steady load


def sig17(ck, dev):
    net = b.colorizers.siggraph17(pretrained=True).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev))
    set_mode(net, False)
    return net


def de_of(name):
    p = Path(f"results/{name}_test.csv")
    if not p.exists():
        return ""
    return round(float(np.mean([float(r["delta_e_ab"]) for r in csv.DictReader(open(p, encoding="utf-8"))])), 2)


def vram_reset(dev):
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()


def vram(dev):
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if dev == "cuda" else ""


def timed(fn, items):
    lat = []
    for x in items:
        s = time.perf_counter()
        fn(x)
        sync()
        lat.append(time.perf_counter() - s)
    return statistics.median(lat)


def loop(fn):
    t, n = time.time(), 0
    while time.time() - t < SECS:
        fn()
        sync()
        n += 1
    return (time.time() - t) / n


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ids = split_ids("test")[:N]
    u8s = [(load_truth(i) * 255).round().astype(np.uint8) for i in ids]
    rows = list(csv.DictReader(open(data.CAST, encoding="utf-8")))
    mean = {r["id"]: np.array([float(r["a_mean"]), float(r["b_mean"])]) for r in rows}
    book = kmeans(np.array([mean[r["id"]] for r in rows if r["split"] == "train"]), 64)
    auto, cast = sig17("checkpoints/sig17ft/best.pt", dev), sig17("checkpoints/sig17ft_cast/best.pt", dev)
    rnet = Net(True).to(dev)
    rnet.load_state_dict(torch.load("checkpoints/fusenet_res_nodonor_long/best.pt", map_location=dev))
    rnet.eval()
    n_sig = sum(p.numel() for p in cast.parameters())
    n_sig_tr = sum(p.numel() for n_, m in cast.named_children() if n_ not in FROZEN for p in m.parameters())
    n_res = sum(p.numel() for p in rnet.parameters())

    @torch.no_grad()
    def render(net, u8, cs):
        l_orig, l_rs = b.colorizers.preprocess_img(u8, HW=(256, 256))
        out = []
        for i in range(0, len(cs), 8):  # chunks of 8, as for the 64-cast cache
            h, m = hints(cs[i:i + 8])
            out.append(net(l_rs.to(dev).expand(len(cs[i:i + 8]), -1, -1, -1), h.to(dev), m.to(dev)).cpu())
        return [np.clip(b.colorizers.postprocess_tens(l_orig, p[None]), 0, 1) for p in torch.cat(out)]

    @torch.no_grad()
    def with_res(u8):
        rgb = render(cast, u8, [book[0]])[0]
        lab = color.rgb2lab(rgb)
        t = lambda x: F.interpolate(torch.from_numpy(np.ascontiguousarray(np.atleast_3d(x).transpose(2, 0, 1))).float()[None],
                                    size=(256, 256), mode="area").to(dev)
        _, r = rnet(t(lab[..., :1]), t(lab[..., 1:]), t(lab[..., 1:]))
        return lab[..., 1:] + F.interpolate(r, size=lab.shape[:2], mode="bilinear")[0].permute(1, 2, 0).cpu().numpy()

    x = torch.randn(1, 1, 256, 256, device=dev)
    h0, m0 = (t.to(dev) for t in hints([None]))
    h1, m1 = (t.to(dev) for t in hints([book[0]]))
    h8, m8 = (t.to(dev) for t in hints(list(book[:8])))
    z = torch.zeros(1, 2, 256, 256, device=dev)
    pieces = [  # name, params M, trainable M, end-to-end fn, forward fn, dE results name
        ("automatic (sig17ft)", n_sig, n_sig_tr, lambda u: render(auto, u, [None]), lambda: auto(x, h0, m0), "sig17ft_none"),
        ("cast model, one render", n_sig, n_sig_tr, lambda u: render(cast, u, [book[0]]), lambda: cast(x, h1, m1), "sig17ft_cast_k64"),
        ("cast model, all 64 renders", n_sig, n_sig_tr, lambda u: render(cast, u, list(book)), lambda: [cast(x.expand(8, -1, -1, -1), h8, m8) for _ in range(8)], "sig17ft_cast_best64"),
        ("cast + residual", n_sig + n_res, n_sig_tr + n_res, with_res, lambda: rnet(x * 50, z, z), "fusenet_res_nodonor_long"),
    ]
    out = []
    with PowerLog() as pw, torch.no_grad():
        for name, n, ntr, e2e, fw, res in pieces:
            for u in u8s[:3]:
                e2e(u)
            vram_reset(dev)
            t0 = time.time()
            s_img = timed(e2e, u8s)
            t1 = time.time()
            t2 = time.time()
            s_fw = loop(fw)
            t3 = time.time()
            out.append({"piece": name, "test_dE_ab": de_of(res), "params_M": round(n / 1e6, 2), "trainable_M": round(ntr / 1e6, 2),
                        "s_per_image_end_to_end": round(s_img, 3), "ms_gpu_forward_256": round(1000 * s_fw, 1),
                        "peak_vram_gb": vram(dev), "_w": ((t0, t1), (t2, t3))})
            print(f"{name}: {s_img:.3f}s per image")

        try:
            from region_edit4 import partition, sam_gen
            gen = sam_gen("checkpoints/sam_vit_b_01ec64.pth", "vit_b")
            sams = []
            for u in u8s[:5]:
                im = Image.fromarray(u)
                im.thumbnail((1024, 1024))
                g = np.asarray(im.convert("L"))
                sams.append(np.repeat(g[..., None], 3, 2))
            gen.generate(sams[0])
            vram_reset(dev)
            t0 = time.time()
            s_img = timed(lambda g: partition(gen.generate(g), g.shape[:2], 0.001, 128), sams)
            t1 = time.time()
            out.append({"piece": "SAM regions (vit_b, 1024px)", "test_dE_ab": de_of("regedit4_fusenet_res_sam_g24p_n2"),
                        "params_M": round(sum(p.numel() for p in gen.predictor.model.parameters()) / 1e6, 2), "trainable_M": 0,
                        "s_per_image_end_to_end": round(s_img, 3), "ms_gpu_forward_256": "",
                        "peak_vram_gb": vram(dev), "_w": ((t0, t1), (t0, t1))})
            print(f"SAM: {s_img:.3f}s per image")
        except Exception as e:  # sam is optional here
            print(f"skipped SAM: {e}")

    I = np.random.rand(776, 1024)
    s_fix = timed(lambda _: [guided(I, I, 24, 2.5e-3) for _ in range(2)], range(10))
    out.append({"piece": "one region fix (guided filter, cpu, 1024px)", "test_dE_ab": "", "params_M": 0, "trainable_M": 0,
                "s_per_image_end_to_end": round(s_fix, 3), "ms_gpu_forward_256": "", "peak_vram_gb": 0, "_w": None})

    for r in out:
        w = r.pop("_w")
        if w is None:
            r["power_w"], r["energy_j_per_image"] = "", ""
            continue
        p_e2e, _ = pw.mean_between(*w[0])
        r["power_w"] = round(p_e2e, 1)
        r["energy_j_per_image"] = round(p_e2e * r["s_per_image_end_to_end"], 1)
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for r in out:
        r["gpu"] = gpu
    with open("results/efficiency_ours.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\non {gpu}:")
    for r in out:
        print(f"{r['piece']}: dE {r['test_dE_ab']}, {r['params_M']}M params ({r['trainable_M']}M trained), "
              f"{r['s_per_image_end_to_end']}s per image, forward {r['ms_gpu_forward_256']}ms, "
              f"vram {r['peak_vram_gb']}GB, {r['power_w']}W, {r['energy_j_per_image']}J per image")
    print("wrote results/efficiency_ours.csv")


if __name__ == "__main__":
    main()
