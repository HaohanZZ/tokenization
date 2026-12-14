"""构建 v1.0 新变体的 maps（复用已训好的 BPE 与 train.bin/val.bin，不重新分词）。

在阶段 1 四变体训练完成后、且需要跑新变体时执行（实例上）：
  python build_extra_maps.py --data data/fmf --text data/en-1.9gb.txt --out data/fmf

产出：
  maps_multi.pt    四码本（前缀/词根/后缀/表记），来自 MultiAffixFactor v0.4
  maps_semantic.pt 四码本（词根/形态/表记/语义类），语义类来自 WordNet lexname
（mul 变体复用 maps_tree.pt，不需要新文件——组合方式在训练时指定）
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from tokenizers.bpe_fast import FastBPE
from tokenizers.tree_factor import TreeFactor
from tokenizers.multi_factor import MultiAffixFactor
from tokenizers.semantic_codebook import SemanticCodebook


def load_bpe(bpe_path):
    obj = json.loads(bpe_path.read_text(encoding="utf-8"))
    bpe = FastBPE()
    bpe.vocab = {int(i): bytes.fromhex(h) for i, h in obj["vocab_hex"].items()}
    bpe.merges = [tuple(x) for x in obj["merges"]]
    bpe.build_ranks()
    # 关键：从 merges 重建合并树（children），否则 TreeFactor 的树剥离失效
    bpe.children = {new_id: (a, b) for a, b, new_id in bpe.merges}
    return bpe


def reconstruct_whole_words(bpe, text_path, max_mb=60):
    """用 encode_fast 重算整词集合与频次（与 prepare 时同口径）。"""
    whole_ids = set()
    whole_freq = Counter()
    read = 0
    with open(text_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            read += len(line.encode("utf-8"))
            for w in line.split():
                ids = bpe.encode_fast(w)
                if len(ids) == 1:
                    whole_ids.add(ids[0])
                    whole_freq[ids[0]] += 1
            if read > max_mb * 1024 * 1024:
                break
    bpe.whole_word_ids = whole_ids
    bpe.whole_word_freq = whole_freq
    return bpe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-head-freq", type=int, default=50)
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out)
    bpe = load_bpe(data / "bpe.json")
    bpe = reconstruct_whole_words(bpe, args.text)
    print(f"vocab={len(bpe.vocab)}, whole_words={len(bpe.whole_word_ids)}")

    # Tree v0.3（供语义类继承 + 复用 R/M/S）
    tf = TreeFactor(min_head_freq=args.min_head_freq, use_string_fallback=True,
                    whole_word_filter=True)
    cb_tree, assign_tree = tf.build(bpe)

    # MultiAffix v0.4
    mf = MultiAffixFactor(min_head_freq=args.min_head_freq)
    cb_multi, assign_multi, maps_multi = mf.build(bpe)
    torch.save({
        "names": maps_multi["names"],
        "sizes": maps_multi["sizes"],
        "maps": [torch.from_numpy(a) for a in maps_multi["maps"]],
    }, out / "maps_multi.pt")
    print(f"maps_multi.pt  sizes={maps_multi['sizes']}")
    for name in ["P 前缀", "F 后缀"]:
        print(f"  {name}: {[s for _, s, _ in cb_multi[name][:15]]}")

    # Semantic（WordNet）
    sem = SemanticCodebook()
    sem_out = sem.build(bpe, assign_tree)
    if sem_out is None:
        print("语义类码本：nltk/wordnet 不可用，跳过 maps_semantic.pt")
    else:
        tree_maps = torch.load(data / "maps_tree.pt", map_location="cpu")
        c_map = torch.from_numpy(sem_out["c_map"])
        sizes = list(tree_maps["sizes"]) + [sem_out["n_classes"]]
        maps = [tree_maps["r_map"], tree_maps["m_map"], tree_maps["s_map"], c_map]
        torch.save({"names": ["R", "M", "S", "C"], "sizes": sizes, "maps": maps},
                   out / "maps_semantic.pt")
        # semantic-random：只打乱 C（保留类频次分布），隔离「接地语义」vs「多一根轴」
        rng = np.random.default_rng(0)
        c_rand = torch.from_numpy(rng.permutation(sem_out["c_map"]))
        torch.save({"names": ["R", "M", "S", "C"], "sizes": sizes,
                    "maps": [tree_maps["r_map"], tree_maps["m_map"], tree_maps["s_map"], c_rand]},
                   out / "maps_semantic_random.pt")
        print(f"maps_semantic.pt / maps_semantic_random.pt  sizes={sizes}  语义类数={sem_out['n_classes']}")
        print(f"  词表覆盖整词有 lexname 的类示例: {list(sem_out['lexnames'].items())[:10]}")


if __name__ == "__main__":
    main()
