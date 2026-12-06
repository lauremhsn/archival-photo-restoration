"""Efficiency numbers for the conditioned UNets (#29): parameters, inference latency, peak
inference VRAM, inference power/energy, plus training time from the logs.

Inference is the real predict path (predict_rgb: full image, short side 256, Lab in/out) on the
57 test images, after a warm-up pass. "end-to-end" includes the CPU colour conversions; "GPU
forward" times only the network on a 256-short-side input. Power is sampled with nvidia-smi every
100 ms while each model runs; energy per image = mean power x seconds per image.

Writes results/efficiency_condunet.csv. Measured on the machine it runs on (here a GTX 1060 6GB).

Usage
  python -m condcolor.efficiency
"""

import csv
import statistics
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage import color

from condcolor import data, text
from condcolor.compare import load as load_scores
from condcolor.predict import load_model, predict_rgb, token_keys
from condcolor.protocol import load_truth, split_ids

# (row name, checkpoint, results name for dE_ab, token mode)
MODELS = [
    ("condunet (zero pad)", "checkpoints/condunet/best.pt", "condunet_real", None),
    ("condunet_r2", "checkpoints/condunet_r2/best.pt", "condunet_r2_real", None),
    ("condunet_reflect", "checkpoints/condunet_reflect/best.pt", "condunet_reflect_real", None),
    ("condunet_cast (+ token)", "checkpoints/condunet_cast/best.pt", "condunet_cast_real_oracle", "oracle"),
]
OUT = Path("results/efficiency_condunet.csv")


def clip_text_params():
    from transformers import CLIPTextModel
    return sum(p.numel() for p in CLIPTextModel.from_pretrained(text.CLIP_NAME).parameters())


def train_info(run):
    with open(Path("outputs/train") / run / "log.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    vram = [float(r["peak_vram_gb"]) for r in rows if r.get("peak_vram_gb")]
    return len(rows), float(rows[-1]["minutes"]), (max(vram) if vram else None)


class PowerLog:
    """nvidia-smi sampling in the background; mean power between two wall-clock times."""

    def __enter__(self):
        self.path = Path(tempfile.mkstemp(suffix=".csv")[1])
        self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw",
                                      "--format=csv,noheader,nounits", "-lms", "100", "-f", str(self.path)])
        time.sleep(1.0)
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait()

    def mean_between(self, t0, t1):
        vals = []
        for line in self.path.read_text().splitlines():
            try:
                ts, p = [s.strip() for s in line.split(",")]
                t = datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp()
                if t0 <= t <= t1:
                    vals.append(float(p))
            except ValueError:
                continue
        return (statistics.mean(vals), len(vals)) if vals else (float("nan"), 0)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    dev = "cuda"
    ids = split_ids("test")
    table = text.load()
    truths = {i: load_truth(i) for i in ids}
    clip_n = clip_text_params()
    print(f"frozen CLIP text encoder: {clip_n / 1e6:.1f}M params (shared by all, run once per caption)")

    rows = []
    with PowerLog() as pw:
        for name, ckpt, res, tok_mode in MODELS:
            net, c = load_model(ckpt, dev)
            n_params = sum(p.numel() for p in net.parameters())
            toks = token_keys(ids, tok_mode) if tok_mode else [None] * len(ids)
            feats = [table[i] for i in ids]

            for i, (f, m), t in list(zip(ids, feats, toks))[:5]:  # warm-up
                predict_rgb(net, truths[i], f, m, 256, dev, t)
            torch.cuda.reset_peak_memory_stats()

            # end-to-end, as predict.py runs it
            sync()
            t0 = time.time()
            lat = []
            for i, (f, m), t in zip(ids, feats, toks):
                s = time.perf_counter()
                predict_rgb(net, truths[i], f, m, 256, dev, t)
                sync()
                lat.append(time.perf_counter() - s)
            t1 = time.time()

            # GPU forward only, 256 x 384 input (the common landscape size), batch 1
            x = torch.randn(1, 1, 256, 384, device=dev)
            f, m = feats[0]
            tok = None if toks[0] is None else torch.tensor([toks[0]], device=dev)
            with torch.no_grad():
                for _ in range(5):
                    net(x, f[None].to(dev), m[None].to(dev), tok)
                sync()
                fw = []
                t2 = time.time()
                while time.time() - t2 < 10:  # ~10 s so the power sampler sees a steady load
                    s = time.perf_counter()
                    net(x, f[None].to(dev), m[None].to(dev), tok)
                    sync()
                    fw.append(time.perf_counter() - s)
                t3 = time.time()

            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            epochs, minutes, train_vram = train_info(c["run"])
            de = float(np.mean(list(load_scores(res, "test").values())))
            e2e = statistics.median(lat)
            row = {"model": name, "gpu": torch.cuda.get_device_name(0), "test_dE_ab": round(de, 2),
                   "params_unet_M": round(n_params / 1e6, 2), "params_clip_text_M": round(clip_n / 1e6, 1),
                   "infer_s_per_image_end_to_end": round(e2e, 3),
                   "infer_ms_gpu_forward_256x384": round(1000 * statistics.median(fw), 1),
                   "infer_peak_vram_gb": round(peak, 2),
                   "_windows": ((t0, t1), (t2, t3)),
                   "train_epochs": epochs, "train_minutes": round(minutes, 1),
                   "train_peak_vram_gb": train_vram if train_vram is not None else ""}
            rows.append(row)
            del net
            torch.cuda.empty_cache()

    # nvidia-smi flushes its file in batches, so read power only after sampling has stopped
    for row in rows:
        (t0, t1), (t2, t3) = row.pop("_windows")
        p_e2e, n_e2e = pw.mean_between(t0, t1)
        p_fw, n_fw = pw.mean_between(t2, t3)
        row["infer_power_w_gpu_busy"] = round(p_fw, 1)
        row["infer_power_w_end_to_end"] = round(p_e2e, 1)
        row["infer_energy_j_per_image"] = round(p_e2e * row["infer_s_per_image_end_to_end"], 1)
        print(f"{row['model']:<24} dE {row['test_dE_ab']:5.2f}  {row['params_unet_M']:5.2f}M  "
              f"e2e {row['infer_s_per_image_end_to_end']:.3f}s  fwd {row['infer_ms_gpu_forward_256x384']}ms  "
              f"vram {row['infer_peak_vram_gb']:.2f}GB  busy {p_fw:.0f}W ({n_fw} samples)  "
              f"e2e {p_e2e:.0f}W ({n_e2e})  {row['infer_energy_j_per_image']} J/img")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
