"""阶段 1 数据准备：训练 BPE → 编码语料为 bin → 构建四变体码本映射。

用法（在矩池云实例上）：
  python prepare_phase1.py --text /data/en.txt --vocab 8192 --out /data/fmf --val-mb 20

产出（--out 目录）：
  bpe.json            合并树（vocab 用 latin-1 存 bytes，merges/children）
  train.bin           uint32 token id 流
  val.bin             uint32 token id 流（held-out）
  meta.json           {vocab_size, val_bytes, train_tokens, val_tokens, ...}
  maps_bpe.pt         空占位（BPE 用普通 embedding，不需要映射）
  maps_tree.pt        {r_map, m_map, s_map, sizes}  int64[V]
  maps_pq.pt          同上（无监督 PQ）
  maps_random.pt      同上（Tree 映射随机打乱）

注意：四个变体共享同一份 BPE 分词（同一 train.bin），只换 embedding 的
因子化方式——这是控制变量设计的关键（见 01-实验设计.md）。
"""
import argparse
import json
import multiprocessing as mp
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

from tokenizers.bpe_fast import FastBPE
from tokenizers.tree_factor import TreeFactor
from tokenizers.pq_factor import PQFactor
from tokenizers.random_factor import RandomFactor

_G = {}


def _init_worker(merges, vocab_bytes):
    bpe = FastBPE()
    bpe.vocab = {i: bytes.fromhex(h) for i, h in vocab_bytes}
    bpe.merges = merges
    bpe.children = {}
    bpe.build_ranks()
    _G["bpe"] = bpe


def _encode_line(line):
    bpe = _G["bpe"]
    ids = []
    for wi, w in enumerate(line.split(" ")):
        if wi > 0:
            ids.append(32)
        ids.extend(bpe.encode_fast(w))
    return ids


def tokenize_text(lines, vocab_bytes, merges, workers):
    with mp.Pool(workers, initializer=_init_worker,
                 initargs=(merges, vocab_bytes)) as pool:
        for i, ids in enumerate(pool.imap(_encode_line, lines, chunksize=256)):
            yield ids
            if i % 200000 == 0 and i:
                print(f"  tokenized lines: {i}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-mb", type=float, default=20.0, help="held-out 验证集大小 MB")
    ap.add_argument("--min-head-freq", type=int, default=50)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- 1) BPE（训练语料 = 前 200MB 采样，避免全量训练 tokenizer 太慢）----
    print("[1/4] 训练 BPE ...", flush=True)
    text_path = Path(args.text)
    sample_lines = []
    sample_bytes = 0
    with open(text_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            sample_lines.append(line)
            sample_bytes += len(line.encode("utf-8"))
            if sample_bytes > 60 * 1024 * 1024:  # 60MB 足够训练 8k 词表（EX02 验证）
                break
    bpe = FastBPE()
    bpe.train(["\n".join(sample_lines)], vocab_size=args.vocab, progress=False)
    print(f"  vocab={len(bpe.vocab)}, merges={len(bpe.merges)}, "
          f"{time.time()-t0:.0f}s", flush=True)

    # 保存 BPE（bytes 用 hex 编码，json 安全）
    bpe_json = {
        "merges": [[a, b, n] for a, b, n in bpe.merges],
        "vocab_hex": {str(i): b.hex() for i, b in bpe.vocab.items()},
    }
    (out / "bpe.json").write_text(json.dumps(bpe_json), encoding="utf-8")

    # ---- 2) 划分 train/val 并编码 ----
    print("[2/4] 编码语料 ...", flush=True)
    val_limit = int(args.val_mb * 1024 * 1024)
    total_bytes = text_path.stat().st_size
    with open(text_path, "rb") as f:
        f.seek(max(0, total_bytes - val_limit))
        tail = f.read()
    nl = tail.find(b"\n")
    if nl != -1:
        tail = tail[nl + 1 :]
    val_text_bytes = len(tail)
    val_path = out / "_val.txt"
    train_path = out / "_train.txt"
    val_path.write_bytes(tail)
    remain = total_bytes - val_text_bytes
    with open(text_path, "rb") as f, open(train_path, "wb") as ftr:
        while remain > 0:
            chunk = f.read(min(8 * 1024 * 1024, remain))
            if not chunk:
                break
            ftr.write(chunk)
            remain -= len(chunk)
    del tail

    vocab_bytes = [(i, b.hex()) for i, b in sorted(bpe.vocab.items())]
    merges = bpe.merges

    def encode_file(path, bin_path, count_bytes=False):
        n_tokens = 0
        n_bytes = 0
        buf = []
        buf_len = 0
        last_report = 0
        with open(path, encoding="utf-8", errors="replace") as f, \
                open(bin_path, "wb") as fb:
            for ids in tokenize_text(f, vocab_bytes, merges, args.workers):
                arr = np.asarray(ids, dtype=np.uint32)
                buf.append(arr)
                buf_len += len(arr)
                n_tokens += len(arr)
                if count_bytes:
                    n_bytes += sum(len(bpe.vocab[i]) for i in ids)
                if buf_len >= 5_000_000:
                    fb.write(np.concatenate(buf).tobytes())
                    buf = []
                    buf_len = 0
                if n_tokens - last_report >= 50_000_000:
                    print(f"    {bin_path.name}: {n_tokens/1e6:.1f}M tokens", flush=True)
                    last_report = n_tokens
            if buf:
                fb.write(np.concatenate(buf).tobytes())
        return n_tokens, n_bytes

    train_tokens, train_bytes = encode_file(train_path, out / "train.bin")
    val_tokens, val_utf8_bytes = encode_file(val_path, out / "val.bin", count_bytes=True)
    print(f"  train: {train_tokens/1e6:.1f}M tokens / {train_bytes/1e6:.1f}MB utf8")
    print(f"  val:   {val_tokens/1e6:.1f}M tokens / {val_utf8_bytes/1e6:.1f}MB utf8")

    # ---- 3) 四变体映射 ----
    print("[3/4] 构建码本映射 ...", flush=True)
    tf = TreeFactor(min_head_freq=args.min_head_freq, use_string_fallback=True,
                    whole_word_filter=True)
    cb_tree, assign_tree = tf.build(bpe)

    def to_maps(assign, vocab_size):
        roots, morphs, surfaces = {}, {None: 0}, {"NONE": 0}
        r_map = np.zeros(vocab_size, dtype=np.int64)
        m_map = np.zeros(vocab_size, dtype=np.int64)
        s_map = np.zeros(vocab_size, dtype=np.int64)
        for tid in range(vocab_size):
            r, m, s = assign.get(tid, (tid, None, "NONE"))
            if r not in roots:
                roots[r] = len(roots)
            if m not in morphs:
                morphs[m] = len(morphs)
            if s not in surfaces:
                surfaces[s] = len(surfaces)
            r_map[tid] = roots[r]
            m_map[tid] = morphs[m]
            s_map[tid] = surfaces[s]
        return r_map, m_map, s_map, (len(roots), len(morphs), len(surfaces))

    import torch
    r_tree, m_tree, s_tree, sizes_tree = to_maps(assign_tree, len(bpe.vocab))
    torch.save({"r_map": torch.from_numpy(r_tree), "m_map": torch.from_numpy(m_tree),
                "s_map": torch.from_numpy(s_tree), "sizes": sizes_tree},
               out / "maps_tree.pt")
    print(f"  tree sizes (R,M,S) = {sizes_tree}")

    # PQ：与 Tree 同大小
    pq = PQFactor(d=768, k=3, seed=0, n_iter=15)
    cb_pq, assign_pq = pq.build(bpe, (sizes_tree[0], sizes_tree[1] - 1, sizes_tree[2] - 1))
    r_pq = np.array([assign_pq[t][0] for t in range(len(bpe.vocab))], dtype=np.int64)
    m_pq = np.array([assign_pq[t][1] for t in range(len(bpe.vocab))], dtype=np.int64)
    s_pq = np.array([assign_pq[t][2] for t in range(len(bpe.vocab))], dtype=np.int64)
    torch.save({"r_map": torch.from_numpy(r_pq), "m_map": torch.from_numpy(m_pq),
                "s_map": torch.from_numpy(s_pq), "sizes": sizes_tree},
               out / "maps_pq.pt")

    # Random：Tree 三元组整体打乱
    rf = RandomFactor()
    assign_rand = rf.build(assign_tree, seed=0)
    r_r, m_r, s_r, _ = to_maps(assign_rand, len(bpe.vocab))
    torch.save({"r_map": torch.from_numpy(r_r), "m_map": torch.from_numpy(m_r),
                "s_map": torch.from_numpy(s_r), "sizes": sizes_tree},
               out / "maps_random.pt")

    # ---- 4) meta ----
    meta = {
        "vocab_size": len(bpe.vocab),
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "val_utf8_bytes": int(val_utf8_bytes),
        "sizes_tree": sizes_tree,
        "text": str(text_path),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for p in (train_path, val_path):
        p.unlink(missing_ok=True)
    print(f"[4/4] 完成，{time.time()-t0:.0f}s。meta -> {out/'meta.json'}", flush=True)


if __name__ == "__main__":
    main()
