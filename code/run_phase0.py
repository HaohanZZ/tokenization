"""阶段 0 冒烟测试：BPE 合并树 -> 三码本 -> 可解释性表格 + 同质性分数。

用法：python run_phase0.py
输出：控制台打印（作为 EX01 记录的素材）。
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

sys.path.insert(0, str(Path(__file__).parent))

from tokenizers.bpe import BPE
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


def homogeneity_all(codebooks):
    """每个码本：码本内平均相似度 vs 码本间平均相似度（char n-gram 余弦近似）。
    阶段 0 用字符 n-gram 近似；阶段 1 必须用训练后的 embedding 重算。"""
    all_codes = [(name, c, s) for name, lst in codebooks.items() for c, s, _ in lst if s != NONE]
    if not all_codes:
        return {}
    # S 表记码是标签（UPPER/CAP/DIAC），char n-gram 余弦无意义，跳过
    all_codes = [(n, c, s) for n, c, s in all_codes if not n.startswith("S ")]
    if not all_codes:
        return {}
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
        iv = sum(intra[name]) / len(intra[name]) if intra[name] else 0.0
        ev = sum(inter[name]) / len(inter[name]) if inter[name] else 0.0
        out[name] = (iv, ev, (iv / ev) if ev else float("inf"))
    return out


def show_table(name, lst, top=15):
    print(f"\n===== {name}（top {top}，按频次）=====")
    for c, s, f in lst[:top]:
        print(f"  {f:>4}  {s!r}")


def main():
    data_path = Path(__file__).parent / "data" / "sample.txt"
    texts = [data_path.read_text(encoding="utf-8")]
    print(f"语料：{data_path.name}（自写样例，约 {len(texts[0].split())} 词，非正式评估语料）")

    # ---- BPE + 合并树 ----
    bpe = BPE()
    bpe.train(texts, vocab_size=512, progress=False)
    print(f"BPE 训练完成：vocab={len(bpe.vocab)}，merges={len(bpe.merges)}")

    demo = "The tokenizer handles walked and walking."
    enc = bpe.encode(demo)
    dec = bpe.decode(enc)
    print(f"编码自检：{demo!r} -> {len(enc)} ids -> {dec!r}")
    assert dec == demo, "encode/decode 往返失败！"

    # ---- Tree-Factor（min_head_freq 用小值适配样例语料；正式按 02 用 50）----
    tf = TreeFactor(min_head_freq=2, max_morph_len=5)
    codebooks, assign = tf.build(bpe)
    print(f"\nTree-Factor 码本规模：R={len(codebooks['R 词根'])}, "
          f"M={len(codebooks['M 形态'])}, S={len(codebooks['S 表记'])}")

    for name in ["R 词根", "M 形态", "S 表记"]:
        show_table(name, codebooks[name])

    # ---- 同质性（char n-gram 近似；S 是标签不是字符串，跳过）----
    print("\n===== 码本同质性（char n-gram 余弦近似；阶段 1 用 embedding 重算；S 跳过）=====")
    print("  码本 | 码本内均值 | 码本间均值 | 比值（>1 = 更同质）")
    for name, (iv, ev, ratio) in homogeneity_all(codebooks).items():
        if name.startswith("S "):
            continue
        print(f"  {name:<8} {iv:>10.4f} {ev:>10.4f} {ratio:>12.2f}")

    # ---- Random 对照：同形状打乱 ----
    rf = RandomFactor()
    assign_rand = rf.build(assign, seed=0)
    n_same_r = sum(1 for t in assign if assign[t][0] == assign_rand[t][0])
    n_same_m = sum(1 for t in assign if assign[t][1] == assign_rand[t][1])
    print(f"\nRandom 对照已构建：{len(assign_rand)} 个 token，"
          f"与 Tree 同根的 {n_same_r} 个、同形态的 {n_same_m} 个（应接近随机水平）")

    # ---- 几个有意思 token 的分解示例 ----
    print("\n===== 分解示例 =====")
    by_str = {}
    for tid, s in {t: bpe.vocab[t].decode("utf-8", errors="backslashreplace") for t in bpe.vocab}.items():
        by_str.setdefault(s, tid)
    for w in ["walked", "Walked", "walking", "tokenization", "Tokenization",
              "unhappy", "useful", "café", "rebuild", "buses"]:
        tid = by_str.get(w)
        if tid is None:
            print(f"  {w!r}: 不在词表")
            continue
        r, m, s = assign[tid]
        rs = bpe.vocab[r].decode("utf-8", errors="backslashreplace")
        ms = bpe.vocab[m].decode("utf-8", errors="backslashreplace") if m is not None else NONE
        print(f"  {w!r} -> 词根={rs!r}, 形态={ms!r}, 表记={s!r}")


if __name__ == "__main__":
    main()
