"""阶段 0 正式评估：真实语料上训练 BPE，构建 Tree-Factor 码本并评估。

用法：
  py -3 -I run_phase0_formal.py --text <txt路径> --vocab 8192 --min_head_freq 50

流程：
  1. FastBPE 训练（保留合并树）
  2. Tree-Factor 构建（min_head_freq=50）
  3. 消融：纯树规则 vs 树+字符串兜底（use_string_fallback）
  4. 码本 top 表 + 同质性（每码本随机采样 500 码，seed=0）
"""
import argparse
import random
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
from tokenizers.tree_factor import TreeFactor, NONE
from tokenizers.random_factor import RandomFactor


def char_vec(s, n=(2, 3)):
    c = Counter()
    for k in n:
        for i in range(len(s) - k + 1):
            c[s[i : i + k]] += 1
    return c


def cos(a, b):
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    return dot / (na * nb)


def homogeneity(codebooks, n_sample=500, seed=0):
    """每码本采样 n_sample 个码（词根码只取 len>=2），算码本内/码本间平均相似度。"""
    rng = random.Random(seed)
    all_codes = []
    for name, lst in codebooks.items():
        cands = [x for x in lst if x[1] != NONE]
        if name.startswith("R"):
            cands = [x for x in cands if len(x[1]) >= 2]
        sample = cands if len(cands) <= n_sample else rng.sample(cands, n_sample)
        for c, s, f in sample:
            all_codes.append((name, c, s))
    vecs = {c: char_vec(s) for _, c, s in all_codes}
    names = {c: name for name, c, s in all_codes}
    intra = defaultdict(list)
    inter = defaultdict(list)
    cs = list(vecs)
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            a, b = cs[i], cs[j]
            v = cos(vecs[a], vecs[b])
            if names[a] == names[b]:
                intra[names[a]].append(v)
            else:
                inter[names[a]].append(v)
                inter[names[b]].append(v)
    out = {}
    for name in codebooks:
        if name.startswith("S"):
            continue
        iv = sum(intra[name]) / len(intra[name]) if intra[name] else 0.0
        ev = sum(inter[name]) / len(inter[name]) if inter[name] else 0.0
        out[name] = (iv, ev, (iv / ev) if ev else float("inf"), len(intra[name]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--min_head_freq", type=int, default=50)
    args = ap.parse_args()

    text_path = Path(args.text)
    texts = [text_path.read_text(encoding="utf-8", errors="replace")]
    n_words = len(texts[0].split())
    print(f"语料：{text_path}（{text_path.stat().st_size/1e6:.1f} MB，{n_words/1e6:.1f}M 词）")

    # ---- 1) BPE ----
    t0 = time.time()
    bpe = FastBPE()
    bpe.train(texts, vocab_size=args.vocab, progress=True)
    print(f"BPE 训练完成：vocab={len(bpe.vocab)}，merges={len(bpe.merges)}，"
          f"用时 {time.time()-t0:.0f}s")

    # ---- 2) 整词统计 ----
    print(f"\n整词 token：{len(bpe.whole_word_ids)} 个；"
          f"整词频次总和 {sum(bpe.whole_word_freq.values())}")

    # ---- 3) Tree-Factor：v0.2 旧证据 vs v0.3 整词证据 ----
    by_str = {}
    for tid, s in {t: bpe.vocab[t].decode("utf-8", errors="backslashreplace")
                   for t in bpe.vocab}.items():
        by_str.setdefault(s, tid)
    for label, ww in [("v0.2（旧证据）", False), ("v0.3（整词证据）", True)]:
        tf = TreeFactor(min_head_freq=args.min_head_freq, use_string_fallback=True,
                        whole_word_filter=ww)
        cb, assign = tf.build(bpe)
        n_morph_tokens = sum(1 for t, (r, m, s) in assign.items() if m is not None)
        print(f"\n===== Tree-Factor {label} =====")
        print(f"码本规模：R={len(cb['R 词根'])}, M={len(cb['M 形态'])}, S={len(cb['S 表记'])}；"
              f"携带词缀 token={n_morph_tokens}/{len(assign)}")
        print(f"== M 形态（top 20）==")
        for c, s, f in cb["M 形态"][:20]:
            print(f"  {f:>7}  {s!r}")
        if ww:
            print("== R 词根（top 20，按语料频次排序，仅显示 len>=2）==")
            shown = 0
            for c, s, f in cb["R 词根"]:
                if len(s) >= 2:
                    wf = bpe.whole_word_freq.get(c, 0)
                    print(f"  {wf:>8}  {s!r}  (共享token数 {f})")
                    shown += 1
                    if shown >= 20:
                        break
            # 消融：纯树 vs 树+字符串兜底（v0.3 上）
            tf_pure = TreeFactor(min_head_freq=args.min_head_freq,
                                 use_string_fallback=False, whole_word_filter=True)
            cb_pure, assign_pure = tf_pure.build(bpe)
            n_morph_pure = sum(1 for t, (r, m, s) in assign_pure.items() if m is not None)
            print(f"\n== 消融（v0.3）==")
            print(f"  纯树规则：M={len(cb_pure['M 形态'])}，携带词缀 token={n_morph_pure}")
            print(f"  树+字符串兜底：M={len(cb['M 形态'])}，携带词缀 token={n_morph_tokens}")
            # Random 对照
            rf = RandomFactor()
            assign_rand = rf.build(assign, seed=0)
            n_same_r = sum(1 for t in assign if assign[t][0] == assign_rand[t][0])
            morph_tids = [t for t in assign if assign[t][1] is not None]
            n_same_m = sum(1 for t in morph_tids if assign[t][1] == assign_rand[t][1])
            m_counts = Counter(assign[t][1] for t in assign)
            exp_same_m = sum(c * c for m, c in m_counts.items() if m is not None) / len(assign)
            print(f"\nRandom 对照（v0.3）：同根 {n_same_r}/{len(assign)}；"
                  f"词缀保留 {n_same_m}/{len(morph_tids)}（随机期望 {exp_same_m:.1f}）")
            # 关键缺陷 #1 复检：碎片误拆是否消除
            print("\n== 缺陷 #1 复检（v0.3 下这些碎片 token 应不再误拆）==")
            for w in ["ined", "ince", "inct", "ints", "inal"]:
                tid = by_str.get(w)
                if tid is None:
                    print(f"  {w!r}: 不在词表")
                    continue
                r, m, s = assign[tid]
                rs = bpe.vocab[r].decode("utf-8", errors="backslashreplace")
                ms = bpe.vocab[m].decode("utf-8", errors="backslashreplace") if m is not None else NONE
                print(f"  {w!r} -> 词根={rs!r}, 形态={ms!r}")


if __name__ == "__main__":
    main()
