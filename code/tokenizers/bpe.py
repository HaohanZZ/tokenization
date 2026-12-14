"""Byte-level BPE with merge-tree retention. 纯标准库，无第三方依赖。

v0 说明：
- 按空白把文本切成「词」，词内做字节级 BPE（不跨词合并）——相当于最简版的
  GPT-2 式 BBPE 预分词；空格不进入合并。
- 训练复杂度 O(合并次数 × 语料长度)，只适合阶段 0 小语料；
  正式训练建议用 sentencepiece/tokenizers 训练，再导出 merge tree
  对接本模块的数据结构（vocab / merges / children）。
"""
from collections import Counter


class BPE:
    """训练后可用的字节级 BPE。

    属性:
        vocab:    dict[int, bytes]      符号 id -> 字节串
        merges:   list[(a, b, new_id)]  合并顺序（自底向上，即合并树按时间展开）
        children: dict[int, (a, b)]     new_id -> 两个孩子（合并树边）
    """

    def __init__(self):
        self.vocab = {}
        self.merges = []
        self.children = []

    def train(self, texts, vocab_size, progress=False):
        """texts: list[str]（已解码文本）。原地训练，返回 self。"""
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self.children = {}
        # 每个「词」是一个字节 id 序列；词之间不合并（空白分词）
        seqs = [list(w.encode("utf-8")) for t in texts for w in t.split() if w]
        next_id = 256
        while len(self.vocab) < vocab_size:
            pairs = Counter()
            for seq in seqs:
                for a, b in zip(seq, seq[1:]):
                    pairs[(a, b)] += 1
            if not pairs:
                break
            (a, b), _ = pairs.most_common(1)[0]
            new_id = next_id
            next_id += 1
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.children[new_id] = (a, b)
            for seq in seqs:
                out = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                seq[:] = out
            self.merges.append((a, b, new_id))
            if progress and len(self.merges) % 100 == 0:
                print(f"  merges={len(self.merges)}, vocab={len(self.vocab)}")
        return self

    def encode(self, text):
        """按合并顺序把文本编码成 id 序列（词内合并，词间以字节 32=空格分隔）。"""
        words = text.split(" ")
        ids = []
        for wi, w in enumerate(words):
            if wi > 0:
                ids.append(32)  # 空格字节
            wids = list(w.encode("utf-8"))
            for a, b, new_id in self.merges:
                out = []
                i = 0
                n = len(wids)
                while i < n:
                    if i < n - 1 and wids[i] == a and wids[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(wids[i])
                        i += 1
                wids = out
            ids.extend(wids)
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
