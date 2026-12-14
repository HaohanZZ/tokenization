"""MultiAffixFactor v0.4：四码本（前缀/词根/后缀/表记），补回 v0.3 丢失的派生词缀与新增前缀。

与 v0.3 的区别：
- 词缀检测同时覆盖「后缀」（右孩子候选）与「前缀」（左孩子候选），证据 = 整词且剩余是整词。
- 分解：先剥一个最长后缀，再剥一个最长前缀，剩余为词根；两步都失败则整词保留。
- 复合词（双词根，如 fire+truck）未实现 → v0.5（需要第二个词根码本）。

输出新 maps 格式：{"names":["P","R","F","S"], "sizes":[...], "maps":[prefix,root,suffix,surface]}
每个 map 是 (V,) 的码 id；前缀/后缀/表记的 NONE = 0。
"""
from collections import Counter

from tokenizers.tree_factor import (strip_diacritics, normalize, surface_pattern)


class MultiAffixFactor:
    def __init__(self, min_head_freq=50, min_morph_len=2, max_morph_len=5, min_root_len=3):
        self.min_head_freq = min_head_freq
        self.min_morph_len = min_morph_len
        self.max_morph_len = max_morph_len
        self.min_root_len = min_root_len

    def build(self, bpe):
        tokens = {tid: bpe.vocab[tid].decode("utf-8", errors="backslashreplace") for tid in bpe.vocab}
        by_str = {}
        for tid, s in tokens.items():
            by_str.setdefault(s, tid)
        whole = getattr(bpe, "whole_word_ids", None) or set()
        whole_freq = getattr(bpe, "whole_word_freq", {})

        # 后缀/前缀证据：候选 = 任意词表中的字母片段（长度 2..max），
        # 证据 = 附着在 ≥N 个整词之后/之前，且剩余部分是整词（对称）。
        suffix_count = Counter()
        prefix_count = Counter()
        for tid in whole:
            t = tokens[tid]
            if len(t) <= self.min_root_len:
                continue
            max_k = min(self.max_morph_len, len(t) - self.min_root_len)
            for k in range(self.min_morph_len, max_k + 1):
                sfx, pfx = t[-k:], t[:k]
                if sfx.isalpha() and sfx in by_str:
                    rem = t[:-k]
                    if rem in by_str and by_str[rem] in whole:
                        suffix_count[by_str[sfx]] += 1
                if pfx.isalpha() and pfx in by_str:
                    rem = t[k:]
                    if rem in by_str and by_str[rem] in whole:
                        prefix_count[by_str[pfx]] += 1
        suffix_ids = {s for s, c in suffix_count.items() if c >= self.min_head_freq}
        prefix_ids = {p for p, c in prefix_count.items() if c >= self.min_head_freq}
        suffixes = sorted(suffix_ids, key=lambda m: -len(tokens[m]))
        prefixes = sorted(prefix_ids, key=lambda m: -len(tokens[m]))

        # 表记（复用 tree_factor 的逻辑）
        groups = {}
        for tid, s in tokens.items():
            groups.setdefault(normalize(s), []).append(tid)
        base_of = {}
        for norm, tids in groups.items():
            if len(tids) == 1:
                base_of[tids[0]] = tids[0]
            else:
                cands = [t for t in tids if surface_pattern(tokens[t]) == "NONE"] or tids
                base = min(cands, key=lambda t: len(tokens[t]))
                for t in tids:
                    base_of[t] = base
        pattern_of = {tid: surface_pattern(tokens[tid]) for tid in tokens}

        def decompose(tid):
            t = tokens[tid]
            suffix = None
            for m in suffixes:
                sm = tokens[m]
                if len(t) - len(sm) >= self.min_root_len and t.endswith(sm) and t[:-len(sm)] in by_str:
                    suffix = m
                    t = t[:-len(sm)]
                    break
            prefix = None
            for m in prefixes:
                sm = tokens[m]
                if len(t) - len(sm) >= self.min_root_len and t.startswith(sm) and t[len(sm):] in by_str:
                    prefix = m
                    t = t[len(sm):]
                    break
            r = by_str.get(t)
            return (base_of.get(r, r) if r is not None else None), prefix, suffix

        assign = {}
        for tid in tokens:
            r, p, f = decompose(tid)
            if r is None:
                r = tid  # 整词保留
            s = pattern_of.get(tid, "NONE")
            assign[tid] = (r, p, f, s)

        # 建码本 + maps
        P = [None] + prefixes
        F = [None] + suffixes
        S = ["NONE"] + sorted({s for _, _, _, s in assign.values() if s != "NONE"},
                              key=lambda x: -sum(1 for a in assign.values() if a[3] == x))
        R = sorted({r for r, *_ in assign.values()},
                   key=lambda x: (-whole_freq.get(x, 0),))
        p_id = {v: i for i, v in enumerate(P)}
        f_id = {v: i for i, v in enumerate(F)}
        s_id = {v: i for i, v in enumerate(S)}
        r_id = {v: i for i, v in enumerate(R)}

        V = len(tokens)
        import numpy as np
        maps = []
        for key, table in (("P", p_id), ("R", r_id), ("F", f_id), ("S", s_id)):
            col = {"P": 1, "R": 0, "F": 2, "S": 3}[key]
            arr = np.zeros(V, dtype=np.int64)
            for tid, a in assign.items():
                arr[tid] = table[a[col]]
            maps.append(arr)
        names = ["P", "R", "F", "S"]
        sizes = [len(P), len(R), len(F), len(S)]
        codebooks = {
            "P 前缀": [(p_id[v], tokens.get(v, "NONE"), suffix_count.get(v, 0)) for v in P],
            "R 词根": [(r_id[v], tokens.get(v, "?"), whole_freq.get(v, 0)) for v in R],
            "F 后缀": [(f_id[v], tokens.get(v, "NONE"), prefix_count.get(v, 0)) for v in F],
            "S 表记": [(s_id[v], v, sum(1 for a in assign.values() if a[3] == v)) for v in S],
        }
        return codebooks, assign, {"names": names, "sizes": sizes, "maps": maps}
