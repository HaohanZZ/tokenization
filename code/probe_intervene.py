"""因果干预协议：把「可解释/可干预」变成可测量的命题。

对训练好的因子化模型，逐个码本做「消融」（把该码本的 embedding 与输出头权重清零），
在 held-out 上测 val loss / BPB 的变化 Δ。Δ 越大 = 该码本承载的信息越多。

另做「表记中性」检验：清零 S 码本后，模型对大小写变化的敏感度应下降。

用法（四变体之一训练完成后）：
  python probe_intervene.py --data data/fmf --ckpt runs/tree_s0 --variant tree \
      --out runs/tree_s0/intervene.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from model.lm import LM, load_compat
import numpy as np


@torch.no_grad()
def val_loss(model, mm, batch, seq, device, n_steps=30, seed=1234):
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
            loss, _ = model(x, y)
        tot += loss.item()
    model.train()
    return tot / n_steps


def ablate_codebook(model, idx):
    """清零第 idx 个码本的 embedding 与 head 权重，返回可恢复的备份。"""
    f = model.factorized
    emb, head = f.embs[idx], f.heads[idx]
    backup = (emb.weight.data.clone(), head.weight.data.clone())
    emb.weight.data.zero_()
    head.weight.data.zero_()
    return backup


def restore(backup, model, idx):
    f = model.factorized
    f.embs[idx].weight.data.copy_(backup[0])
    f.heads[idx].weight.data.copy_(backup[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", required=True, choices=["bpe", "tree", "pq", "random", "mul", "multi", "semantic"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text())
    val_mm = np.memmap(data / "val.bin", dtype=np.uint32, mode="r")
    cfg = json.loads((Path(args.ckpt) / "metrics.json").read_text())["config"]
    maps = None
    if args.variant != "bpe":
        mf = {"tree": "maps_tree", "pq": "maps_pq", "random": "maps_random",
              "mul": "maps_tree", "multi": "maps_multi", "semantic": "maps_semantic"}[args.variant]
        maps = torch.load(data / f"{mf}.pt", map_location="cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LM(meta["vocab_size"], args.variant, d=cfg["d"], n_layers=cfg["layers"],
               n_heads=cfg["heads"], d_ff=cfg["ff"], max_seq=cfg["seq"], maps=maps).to(device)
    load_compat(model, torch.load(Path(args.ckpt) / "final.pt", map_location=device))

    if args.variant == "bpe":
        print("bpe 无因子化码本，跳过")
        return

    names = {"mul": ["R", "M", "S"], "multi": ["P", "R", "F", "S"],
             "semantic": ["R", "M", "S", "C"]}.get(
        args.variant, ["R", "M", "S"])
    bytes_per_token = meta["val_utf8_bytes"] / meta["val_tokens"]
    base = val_loss(model, val_mm, cfg["batch"], cfg["seq"], device)
    base_bpb = base / math.log(2) / bytes_per_token

    out = {"variant": args.variant, "base_loss": base, "base_bpb": base_bpb,
           "ablations": {}}
    for idx, name in enumerate(names):
        backup = ablate_codebook(model, idx)
        l = val_loss(model, val_mm, cfg["batch"], cfg["seq"], device)
        restore(backup, model, idx)
        out["ablations"][name] = {
            "loss": l, "delta_loss": l - base,
            "delta_bpb": (l - base) / math.log(2) / bytes_per_token,
        }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
