"""语义类码本：WordNet 第一义项的 lexname（如 noun.person、verb.motion）作为「语义类」。

- 整词 token → 第一义项 lexname → 语义类 id。
- 非整词 token → 继承其 TreeFactor 词根（assign_tree 的 r）的语义类；根也缺 → NONE(0)。
- 依赖 nltk + wordnet 数据；缺失时 build 返回 None（调用方跳过 semantic 变体）。

这是「grounded 语义类码本」（区别于 PQ 的伪 concept）的最小实现：
lexname 是 WordNet 的语言学家标注（45 类），人类可读、可解释。
局限：仅英文、仅覆盖 WordNet 词条、第一义项是粗消歧。文档记录于 05 与 EX05。
"""


class SemanticCodebook:
    def build(self, bpe, assign_tree):
        try:
            from nltk.corpus import wordnet as wn
        except Exception:
            return None

        tokens = {tid: bpe.vocab[tid].decode("utf-8", errors="backslashreplace") for tid in bpe.vocab}
        whole = getattr(bpe, "whole_word_ids", None) or set()

        # 整词 -> lexname
        lexname_of = {}  # tid -> lexname str
        for tid in whole:
            w = tokens[tid].lower()
            if not w.isalpha():
                continue
            ss = wn.synsets(w)
            if ss:
                lexname_of[tid] = ss[0].lexname()  # e.g. 'noun.person'

        lexname_to_id = {}
        import numpy as np
        V = len(tokens)
        c_map = np.zeros(V, dtype=np.int64)
        for tid in tokens:
            if tid in lexname_of:
                cid = lexname_to_id.setdefault(lexname_of[tid], len(lexname_to_id) + 1)
            else:
                r = assign_tree.get(tid, (tid, None, "NONE"))[0]
                if r in lexname_of:
                    cid = lexname_to_id.setdefault(lexname_of[r], len(lexname_to_id) + 1)
                else:
                    cid = 0  # NONE
            c_map[tid] = cid
        return {"c_map": c_map, "n_classes": len(lexname_to_id) + 1,
                "lexnames": {v: k for k, v in lexname_to_id.items()}}
