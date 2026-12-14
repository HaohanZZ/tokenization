"""H3 形态泛化探针：在 held-out 文本上，比较各变体对「稀有形态词」的 token loss。

思路：
- BPE 与因子化变体共享同一分词，token 跨度完全一致，可直接逐 token 比较。
- 从 held-out 文本的前 200MB 统计词频；定义「稀有形态词」= 以 ed/ing/er/ly 结尾、
  长度>=5、且语料频次 < --rare-freq 的词。
- 对这些词覆盖的 token 计算平均 nats/token；同时计算非目标 token 作为对照。
- H3 预期：Tree 在稀有形态词上的 loss 相对 BPE 的改善，显著大于非目标 token 上的改善。

用法：
  python probe_morph.py --data data/fmf --text data/en-1.9gb.txt \
      --ckpt runs/tree_s0 --variant tree --out runs/tree_s0/probe.json
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from model.lm import LM, load_compat
from tokenizers.bpe_fast import FastBPE

SUFFIXES = ("ed", "ing", "er", "ly")


def load_bpe(data_dir):
    obj = json.loads((data_dir / "bpe.json").read_text(encoding="utf-8"))
    bpe = FastBPE()
    bpe.vocab = {int(i): bytes.fromhex(h) for i, h in obj["vocab_hex"].items()}
    bpe.merges = [tuple(x) for x in obj["merges"]]
    bpe.build_ranks()
    return bpe


def word_freq(text_path, max_mb=200):
    freq = Counter()
    read = 0
    with open(text_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            read += len(line.encode("utf-8"))
            freq.update(line.split())
            if read > max_mb * 1024 * 1024:
                break
    return freq


def is_morph_word(w):
    lw = w.lower().strip(".,!?;:\"'()[]")
    return len(lw) >= 5 and lw.endswith(SUFFIXES) and lw.isalpha()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", required=True, choices=["bpe", "tree", "pq", "random"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rare-freq", type=int, default=20)
    ap.add_argument("--max-lines", type=int, default=20000)
    args = ap.parse_args()

    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    bpe = load_bpe(data)
    freq = word_freq(args.text)

    cfg = json.loads((Path(args.ckpt) / "metrics.json").read_text())["config"]
    maps = None
    if args.variant != "bpe":
        maps = torch.load(data / f"maps_{args.variant}.pt", map_location="cpu")
    model = LM(meta["vocab_size"], args.variant, d=cfg["d"], n_layers=cfg["layers"],
               n_heads=cfg["heads"], d_ff=cfg["ff"], max_seq=cfg["seq"],
               maps=maps).cuda()
    load_compat(model, torch.load(Path(args.ckpt) / "final.pt", map_location="cuda"))
    model.eval()

    tot_morph = tot_plain = 0.0
    n_morph = n_plain = 0
    n_lines = 0
    with torch.no_grad(), open(args.text, encoding="utf-8", errors="replace") as f:
        for line in f:
            n_lines += 1
            if n_lines > args.max_lines:
                break
            ids, mask = [], []
            for wi, w in enumerate(line.split(" ")):
                if wi > 0:
                    ids.append(32)
                    mask.append(False)
                wid = list(bpe.encode_fast(w))
                target = is_morph_word(w) and freq.get(w, 0) < args.rare_freq
                ids.extend(wid)
                mask.extend([target] * len(wid))
            if len(ids) < 8:
                continue
            ids = ids[: cfg["seq"]]
            mask = mask[: cfg["seq"]]
            x = torch.tensor([ids[:-1]], device="cuda")
            y = torch.tensor([ids[1:]], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logits = model(x, y)
            logp = torch.log_softmax(logits.float(), dim=-1)
            tok = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
            m = torch.tensor(mask[1:], device="cuda")
            if m.any():
                tot_morph += (-tok[m]).sum().item()
                n_morph += int(m.sum())
            if (~m).any():
                tot_plain += (-tok[~m]).sum().item()
                n_plain += int((~m).sum())

    res = {
        "variant": args.variant,
        "lines": min(n_lines, args.max_lines),
        "morph_tokens": n_morph,
        "plain_tokens": n_plain,
        "morph_loss": tot_morph / max(1, n_morph),
        "plain_loss": tot_plain / max(1, n_plain),
        "morph_ppl": math.exp(tot_morph / max(1, n_morph)),
        "plain_ppl": math.exp(tot_plain / max(1, n_plain)),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
