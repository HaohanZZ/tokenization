"""H7 swap-C 干预：检验语义类码本是否被模型真正使用（可干预性的量化）。

原理：
- semantic（grounded C）：全局打乱 C 码（换到错误语义类）→ val loss 应上升 Δ>0，
  说明模型依赖 C 的接地语义。
- semantic_random（C 已是随机）：再打乱 → Δ≈0，说明 C 本来就是噪音。

用法：
  python probe_semantic.py --data data/fmf --ckpt-sem runs/semantic_s0 \
      --ckpt-rand runs/semantic_random_s0 --out runs/swap_c.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from model.lm import LM, load_compat


@torch.no_grad()
def loss_of(model, mm, batch, seq, device, seed=1234, n_steps=30):
    model.eval()
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(n_steps):
        n = mm.shape[0]
        offs = rng.integers(0, n - seq - 1, size=batch)
        x = np.stack([mm[o:o + seq] for o in offs])
        y = np.stack([mm[o + 1:o + seq + 1] for o in offs])
        x = torch.from_numpy(x.astype(np.int64)).to(device)
        y = torch.from_numpy(y.astype(np.int64)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = model(x, y)
        tot += l.item()
    return tot / n_steps


def load(data, ckpt, variant):
    meta = json.loads((data / "meta.json").read_text())
    mm = np.memmap(data / "val.bin", dtype=np.uint32, mode="r")
    cfg = json.loads((Path(ckpt) / "metrics.json").read_text())["config"]
    mf = {"semantic": "maps_semantic", "semantic_random": "maps_semantic_random"}[variant]
    maps = torch.load(data / f"{mf}.pt", map_location="cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LM(meta["vocab_size"], variant, d=cfg["d"], n_layers=cfg["layers"],
               n_heads=cfg["heads"], d_ff=cfg["ff"], max_seq=cfg["seq"], maps=maps).to(device)
    load_compat(model, torch.load(Path(ckpt) / "final.pt", map_location=device))
    return model, mm, cfg, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-sem", required=True)
    ap.add_argument("--ckpt-rand", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = Path(args.data)
    out = {}
    for name, ckpt, variant in (("semantic", args.ckpt_sem, "semantic"),
                                ("semantic_random", args.ckpt_rand, "semantic_random")):
        model, mm, cfg, device = load(data, ckpt, variant)
        base = loss_of(model, mm, cfg["batch"], cfg["seq"], device)
        # swap C：maps3 是第 4 个码本（C），用新 seed 全局打乱
        c_orig = model.maps3.cpu().numpy()
        rng = np.random.default_rng(999)
        c_new = rng.permutation(c_orig)
        model.maps3.copy_(torch.from_numpy(c_new).to(device))
        swapped = loss_of(model, mm, cfg["batch"], cfg["seq"], device)
        bpt = json.loads((data / "meta.json").read_text())["val_utf8_bytes"] / \
              json.loads((data / "meta.json").read_text())["val_tokens"]
        out[name] = {
            "base_loss": base,
            "swapped_loss": swapped,
            "delta_loss": swapped - base,
            "delta_bpb": (swapped - base) / math.log(2) / bpt,
        }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
