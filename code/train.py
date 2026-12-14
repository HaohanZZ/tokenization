"""阶段 1 训练：四变体控制变量对照。

用法（矩池云实例）：
  python train.py --variant tree --data /data/fmf --tokens 500000000 \
      --batch 16 --seq 512 --lr 3e-4 --seed 0 --out /data/fmf/runs/tree_s0

四变体：bpe / tree / pq / random（只换 embedding 结构，其余逐项一致）。
产出：metrics.json（含 val BPB）+ final.pt。
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from model.lm import LM


def get_batch(mm, batch, seq, device, rng):
    n = mm.shape[0]
    offs = rng.integers(0, n - seq - 1, size=batch)
    x = np.stack([mm[o : o + seq] for o in offs])
    y = np.stack([mm[o + 1 : o + seq + 1] for o in offs])
    return (torch.from_numpy(x.astype(np.int64)).to(device),
            torch.from_numpy(y.astype(np.int64)).to(device))


@torch.no_grad()
def evaluate(model, mm, batch, seq, device, n_steps, seed=1234):
    model.eval()
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(n_steps):
        x, y = get_batch(mm, batch, seq, device, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model(x, y)
        tot += loss.item()
    model.train()
    return tot / n_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["bpe", "tree", "pq", "random", "mul", "multi",
                             "semantic", "semantic_random"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokens", type=int, default=500_000_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=2048)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    train_mm = np.memmap(data / "train.bin", dtype=np.uint32, mode="r")
    val_mm = np.memmap(data / "val.bin", dtype=np.uint32, mode="r")
    print(f"train tokens={len(train_mm)/1e6:.1f}M val tokens={len(val_mm)/1e6:.1f}M")

    maps = None
    if args.variant != "bpe":
        map_file = {"tree": "maps_tree", "pq": "maps_pq", "random": "maps_random",
                    "mul": "maps_tree", "multi": "maps_multi",
                    "semantic": "maps_semantic",
                    "semantic_random": "maps_semantic_random"}[args.variant]
        maps = torch.load(data / f"{map_file}.pt", map_location="cpu")
    model = LM(meta["vocab_size"], args.variant, d=args.d, n_layers=args.layers,
               n_heads=args.heads, d_ff=args.ff, max_seq=args.seq, maps=maps).to(device)
    n_params = model.num_params()
    print(f"variant={args.variant} params={n_params/1e6:.1f}M device={device}")

    steps_per_epoch = len(train_mm) // (args.batch * args.seq)
    total_steps = max(1, args.tokens // (args.batch * args.seq))
    warmup = max(1, int(0.05 * total_steps))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def lr_at(step):
        if step < warmup:
            return args.lr * step / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    bytes_per_token = meta["val_utf8_bytes"] / meta["val_tokens"]
    t0 = time.time()
    tokens_seen = 0
    for step in range(1, total_steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train_mm, args.batch, args.seq, device, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += args.batch * args.seq

        if step % 100 == 0:
            elapsed = time.time() - t0
            print(f"step {step}/{total_steps} loss={loss.item():.4f} "
                  f"lr={lr_at(step):.2e} tok/s={tokens_seen/elapsed:,.0f} "
                  f"elapsed={elapsed/60:.1f}m", flush=True)

    val_loss = evaluate(model, val_mm, args.batch, args.seq, device, args.eval_steps)
    bpb = val_loss / math.log(2) / bytes_per_token
    metrics = {
        "variant": args.variant, "seed": args.seed, "params": n_params,
        "tokens_seen": tokens_seen, "total_steps": total_steps,
        "val_loss_nats": val_loss, "val_bpb": bpb,
        "bytes_per_token": bytes_per_token,
        "wall_sec": time.time() - t0,
        "config": vars(args),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out / "final.pt")
    print(f"DONE {args.variant} seed={args.seed} BPB={bpb:.4f} "
          f"loss={val_loss:.4f} wall={metrics['wall_sec']/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
