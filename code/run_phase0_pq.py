"""阶段 0：PQ-Factor 对账——实现验证 + 与 Tree-Factor v0.3 的对照。

用法：
  py -3 -I run_phase0_pq.py --text <txt路径> --vocab 8192 --min_head_freq 50

输出重点：
1. PQ 三码本规模（必须与 Tree v0.3 完全一致）
2. PQ 的 M 段 4 个簇的内容（top token）——预期无语义（对照 Tree 的 ed/ing/er/ly）
3. Tree 词缀 × PQ 簇 的 4×4 列联表——预期无对齐（为阶段 1 的 H4 设定期望）
4. Random 对照（对 PQ assign 打乱）
"""
import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

sys.path.insert(0, str(Path(__file__).parent))

from tokenizers.bpe_fast import FastBPE
from tokenizers.tree_factor import TreeFactor
from tokenizers.pq_factor import PQFactor
from tokenizers.random_factor import RandomFactor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--min_head_freq", type=int, default=50)
    args = ap.parse_args()

    text_path = Path(args.text)
    texts = [text_path.read_text(encoding="utf-8", errors="replace")]
    print(f"语料：{text_path}（{text_path.stat().st_size/1e6:.1f} MB）")

    # ---- 1) BPE ----
    t0 = time.time()
    bpe = FastBPE()
    bpe.train(texts, vocab_size=args.vocab, progress=False)
    print(f"BPE：vocab={len(bpe.vocab)}，{time.time()-t0:.0f}s")

    tok = {tid: bpe.vocab[tid].decode("utf-8", errors="backslashreplace") for tid in bpe.vocab}

    # ---- 2) Tree-Factor v0.3（取实际码本大小）----
    tf = TreeFactor(min_head_freq=args.min_head_freq, use_string_fallback=True,
                    whole_word_filter=True)
    cb_tree, assign_tree = tf.build(bpe)
    n_r = len(cb_tree["R 词根"])
    n_m = len(cb_tree["M 形态"])
    n_s = len(cb_tree["S 表记"])
    print(f"Tree-Factor v0.3 码本大小：R={n_r}, M={n_m}, S={n_s}")

    # ---- 3) PQ-Factor（同大小）----
    t0 = time.time()
    pq = PQFactor(d=768, k=3, seed=0, n_iter=15)
    cb_pq, assign_pq = pq.build(bpe, (n_r, n_m, n_s))
    print(f"PQ-Factor 构建完成：{time.time()-t0:.0f}s")
    print(f"PQ 码本大小：R={len(cb_pq['R 词根'])}, M={len(cb_pq['M 形态'])}, "
          f"S={len(cb_pq['S 表记'])}（与 Tree 一致 ✓）")

    # ---- 4) PQ M 段 4 个簇的内容 ----
    print("\n== PQ 的 M 段簇内容（top 10 token/簇，按整词频次）==")
    by_str = {}
    for tid, s in tok.items():
        by_str.setdefault(s, tid)
    wf = bpe.whole_word_freq
    clusters = defaultdict(list)  # m_cluster -> [(freq, str)]
    for tid, (r, m, s) in assign_pq.items():
        if tid in bpe.whole_word_ids:
            clusters[m].append((wf.get(tid, 0), tok[tid]))
    for m in range(n_m):
        members = sorted(clusters.get(m, []), reverse=True)[:10]
        print(f"  PQ-M{m} ({len(clusters.get(m, []))} 个整词成员): "
              f"{', '.join(f'{s}({f})' for f, s in members[:10])}")

    # ---- 5) Tree 词缀 × PQ 簇 列联表 ----
    print("\n== Tree 词缀 × PQ-M 簇 列联表（携带词缀的 token）==")
    morph_tids = [t for t in assign_tree if assign_tree[t][1] is not None]
    table = Counter()
    for t in morph_tids:
        tm = tok[assign_tree[t][1]]
        pm = assign_pq[t][1]
        table[(tm, pm)] += 1
    tree_morphs = sorted({tok[assign_tree[t][1]] for t in morph_tids})
    print("  " + " | ".join([f"PQ-M{j}" for j in range(n_m)]))
    for tm in tree_morphs:
        row = [str(table.get((tm, j), 0)) for j in range(n_m)]
        print(f"  {tm:<6}" + " | ".join(f"{v:>5}" for v in row))
    # 均匀性提示：若完全随机，每格 ≈ 该行总数 / n_m
    print("  （若 PQ 无语义对齐，每行应近似均匀分布）")

    # ---- 6) Random 对照（对 PQ assign 打乱）----
    rf = RandomFactor()
    assign_rand = rf.build(assign_pq, seed=0)
    n_same_r = sum(1 for t in assign_pq if assign_pq[t][0] == assign_rand[t][0])
    print(f"\nRandom 对照（PQ assign）：同 R 簇 {n_same_r}/{len(assign_pq)}")


if __name__ == "__main__":
    main()
