"""Tree-Factor v0：从 BPE 合并树继承 (词根/形态/表记) 三码本。

v0 角色判定规则（规则的敏感度是方法贡献之一，会在消融中验证）：
1. 表记(surface)：normalize = 小写 + 去变音，按此归组；组内无表记变化者
   （或最短者）为「规范形」，其余 token 的表记码 = 大小写/变音模式。
2. 形态(morph)：候选 = 合并树中作为「右孩子」出现的片段；
   证据 = 以该片段结尾的更长的最终 token 数量 >= min_head_freq（跨词根通用性）。
3. 词根(root)：先尝试沿合并树向上剥离词缀（右孩子 ∈ morph_ids）；
   树剥离失败则用「最长词缀后缀匹配且剩余部分在词表中」的字符串级剥离；
   最后对词根做表记规范化。
"""
import unicodedata
from collections import Counter, defaultdict

NONE = "<NONE>"


def strip_diacritics(s):
    n = unicodedata.normalize("NFD", s)
    return "".join(c for c in n if not unicodedata.combining(c))


def normalize(s):
    return strip_diacritics(s).lower()


def surface_pattern(s):
    """表记模式粗分类。'NONE' 表示无表记变化。"""
    has_diac = strip_diacritics(s) != s
    if s.isupper():
        return "UPPER+DIAC" if has_diac else "UPPER"
    if s and s[0].isupper():
        return "CAP+DIAC" if has_diac else "CAP"
    return "DIAC" if has_diac else "NONE"


class TreeFactor:
    def __init__(self, min_head_freq=50, max_morph_len=5, min_morph_len=2, min_root_len=3,
                 use_string_fallback=True, whole_word_filter=True):
        self.min_head_freq = min_head_freq
        self.max_morph_len = max_morph_len
        self.min_morph_len = min_morph_len  # v0.1：单字母词缀污染，排除 len=1
        self.min_root_len = min_root_len    # v0.1：剩余词根过短视为整词
        self.use_string_fallback = use_string_fallback  # 消融开关：纯树 vs 树+字符串兜底
        self.whole_word_filter = whole_word_filter  # v0.3：词缀证据只统计整词（False=v0.2 旧证据）

    def build(self, bpe):
        """返回 (codebooks, assign)。

        codebooks: dict[码本名 -> list[(code, 字符串, 频次)]]
        assign:    dict[tid -> (r, m, s)]；r/m 为 BPE 符号 id，s 为表记模式字符串或 "NONE"
        """
        tokens = {tid: bpe.vocab[tid].decode("utf-8", errors="backslashreplace") for tid in bpe.vocab}
        by_str = {}
        for tid, s in tokens.items():
            by_str.setdefault(s, tid)

        # ---- 1) 表记分组 ----
        groups = defaultdict(list)
        for tid, s in tokens.items():
            groups[normalize(s)].append(tid)
        base_of = {}
        for norm, tids in groups.items():
            if len(tids) == 1:
                base_of[tids[0]] = tids[0]
            else:
                cands = [t for t in tids if surface_pattern(tokens[t]) == "NONE"]
                cands = cands or tids
                base = min(cands, key=lambda t: len(tokens[t]))
                for t in tids:
                    base_of[t] = base
        pattern_of = {tid: surface_pattern(tokens[tid]) for tid in tokens}

        # ---- 2) 形态：树候选 + 跨词根证据 ----
        whole_ids = getattr(bpe, "whole_word_ids", None)
        whole_freq = getattr(bpe, "whole_word_freq", {})
        candidates = set()
        for new_id, (a, b) in bpe.children.items():
            sb = tokens.get(b, "")
            if sb.isalpha() and self.min_morph_len <= len(sb) <= self.max_morph_len:
                candidates.add(b)
        morph_ids = set()
        if self.whole_word_filter and whole_ids is not None:
            # v0.3(a)：证据 = 附着在 ≥N 个「整词」之后，且剩余部分也是整词
            # 反向索引：每个整词贡献其合法后缀的证据，O(整词数 × 后缀长度)
            head_count = Counter()
            for tid in whole_ids:
                t = tokens[tid]
                if len(t) <= self.min_root_len:
                    continue
                max_k = min(self.max_morph_len, len(t) - self.min_root_len)
                for k in range(self.min_morph_len, max_k + 1):
                    suffix = t[-k:]
                    if not suffix.isalpha():
                        continue
                    if suffix in by_str and by_str[suffix] in candidates:
                        rem = t[:-k]
                        if rem in by_str and by_str[rem] in whole_ids:
                            head_count[by_str[suffix]] += 1
            morph_ids = {m for m, n in head_count.items() if n >= self.min_head_freq}
        else:
            # v0.2 旧证据：以该片段结尾的更长的词表 token 数（不要求整词）
            for b in candidates:
                sb = tokens[b]
                n_heads = sum(
                    1
                    for tid, t in tokens.items()
                    if len(t) - len(sb) >= self.min_root_len and t.endswith(sb)
                )
                if n_heads >= self.min_head_freq:
                    morph_ids.add(b)
        morphs_by_len = sorted(morph_ids, key=lambda m: -len(tokens[m]))

        # ---- 3) 赋码：先树剥离，后（可选）字符串剥离 ----
        def decompose(tid):
            if tid in bpe.children:
                a, b = bpe.children[tid]
                if b in morph_ids:
                    return a, b
            if self.use_string_fallback:
                t = tokens[tid]
                for m in morphs_by_len:
                    sm = tokens[m]
                    if len(t) - len(sm) >= self.min_root_len and t.endswith(sm):
                        rem = t[: len(t) - len(sm)]
                        if rem in by_str:
                            # v0.3(b)：剩余部分必须是整词
                            if self.whole_word_filter and whole_ids is not None \
                                    and by_str[rem] not in whole_ids:
                                continue
                            return by_str[rem], m
            return tid, None

        assign = {}
        for tid in tokens:
            r, m = decompose(tid)
            r = base_of.get(r, r)
            s = pattern_of.get(tid, "NONE")
            assign[tid] = (r, m, s)

        # ---- 4) 建码本 ----
        r_freq, m_freq, s_freq = Counter(), Counter(), Counter()
        for tid, (r, m, s) in assign.items():
            r_freq[r] += 1
            m_freq[m] += 1
            s_freq[s] += 1
        # v0.3(c)：R 码本按语料频次（整词频次）排序，其次按共享 token 数
        if whole_freq:
            R = sorted(r_freq, key=lambda x: (-whole_freq.get(x, 0), -r_freq[x]))
        else:
            R = sorted(r_freq, key=lambda x: -r_freq[x])
        M = sorted((m for m in m_freq if m is not None), key=lambda x: -m_freq[x])
        S = sorted((s for s in s_freq if s != "NONE"), key=lambda x: -s_freq[x])

        codebooks = {
            "R 词根": [(r, tokens.get(r, "?"), r_freq[r]) for r in R],
            "M 形态": [(m, tokens.get(m, "?"), m_freq[m]) for m in M],
            "S 表记": [(s, s, s_freq[s]) for s in S],
        }
        return codebooks, assign
