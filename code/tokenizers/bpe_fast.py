"""高效 byte-level BPE（词频 + 堆），保留合并树，接口与 bpe.BPE 兼容。

算法（Sennrich 式）：
- 先统计词频（按空白切词），每个词用 byte 序列表示。
- 维护 pair -> 频次 的映射（pair 频次 = 包含该 pair 的词频之和），用最大堆取最高频 pair。
- 每次合并后只更新受影响的词（词内 pair 集合变化），全局 O(总 pair 更新)。
- 平局决胜：同频 pair 取符号 id 最小者（(a, b) 字典序），与朴素 bpe.py 的
  「先见先得」不同——两者都是合法 BPE，但 merge 顺序会分叉。
  历史 bug（已修复）：频次下降的 pair 曾因只留过期堆条目而不可见，
  现用 touched 集合在每步末按当前频次统一重压堆；check_invariant=True 可自检。

复杂度和内存对 50–200MB 文本、vocab 8k–32k 是分钟级。

接口与 bpe.BPE 相同：vocab / merges / children / encode / decode。
"""
import heapq
from collections import Counter, defaultdict


class FastBPE:
    def __init__(self):
        self.vocab = {}
        self.merges = []          # [(a, b, new_id), ...] 合并顺序
        self.children = {}        # new_id -> (a, b)

    def train(self, texts, vocab_size, progress=False, check_invariant=False):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self.children = {}

        # 词频（按空白切词；空格不参与合并，与 bpe.py 一致）
        wfreq = Counter()
        for t in texts:
            wfreq.update(t.split())

        # 词 -> byte id 序列；pair -> 出现该 pair 的词集合（用于快速更新）
        words = {}                    # word str -> list[int]
        pair_freq = Counter()         # (a, b) -> 频次
        pair_words = defaultdict(set)  # (a, b) -> set(word str)
        for w, f in wfreq.items():
            seq = list(w.encode("utf-8"))
            words[w] = seq
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_freq[p] += f
                pair_words[p].add(w)

        # 最大堆：(-freq, a, b)
        heap = [(-f, a, b) for (a, b), f in pair_freq.items()]
        heapq.heapify(heap)

        next_id = 256
        while len(self.vocab) < vocab_size and heap:
            # 弹出仍有效的最高频 pair
            while heap:
                neg_f, a, b = heapq.heappop(heap)
                if (a, b) in pair_freq and pair_freq[(a, b)] == -neg_f:
                    break
            else:
                break
            if pair_freq[(a, b)] <= 0:
                break

            if check_invariant:
                assert pair_freq[(a, b)] == max(pair_freq.values()), (
                    f"invariant violated: chosen freq {pair_freq[(a, b)]} != max {max(pair_freq.values())}"
                )

            new_id = next_id
            next_id += 1
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.children[new_id] = (a, b)
            self.merges.append((a, b, new_id))

            # 更新含 (a,b) 的词；所有频次变化的 pair 记入 touched，结束后统一重压堆
            affected = list(pair_words[(a, b)])
            del pair_freq[(a, b)]
            del pair_words[(a, b)]
            touched = set()
            for w in affected:
                f = wfreq[w]
                seq = words[w]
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
                # 删除旧 pair 计数
                for i in range(n - 1):
                    p = (seq[i], seq[i + 1])
                    pair_freq[p] -= f
                    pair_words[p].discard(w)
                    touched.add(p)
                    if pair_freq[p] <= 0:
                        pair_freq.pop(p, None)
                        pair_words.pop(p, None)
                # 加新 pair 计数
                words[w] = out
                for i in range(len(out) - 1):
                    p = (out[i], out[i + 1])
                    pair_freq[p] += f
                    pair_words[p].add(w)
                    touched.add(p)
            # 受影响 pair 按当前频次重压堆（含频次下降的 pair，修复其不可见问题）
            for p in touched:
                if p in pair_freq:
                    heapq.heappush(heap, (-pair_freq[p], p[0], p[1]))

            if progress and len(self.merges) % 1000 == 0:
                print(f"  merges={len(self.merges)}, vocab={len(self.vocab)}")
        # v0.3 用：整词 token（词完整合并成单个 token）及其语料频次
        self.whole_word_ids = set()
        self.whole_word_freq = {}
        for w, seq in words.items():
            if len(seq) == 1:
                self.whole_word_ids.add(seq[0])
                self.whole_word_freq[seq[0]] = self.whole_word_freq.get(seq[0], 0) + wfreq[w]
        return self

    def build_ranks(self):
        """构建 merge 优先级表，供 encode_fast 使用。"""
        self.ranks = {(a, b): i for i, (a, b, _) in enumerate(self.merges)}
        return self

    def encode_fast(self, word):
        """按 merge 优先级编码单个词（不处理空格）。带词级缓存。

        与 encode() 等价，但复杂度是 O(词长²) 而非 O(合并数×词长)，
        适合正式语料（500M token 级）。
        """
        if not hasattr(self, "_cache"):
            self._cache = {}
            self.build_ranks()
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = list(word.encode("utf-8"))
        ranks = self.ranks
        while len(ids) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:
                break
            new_id = self.merges[best_rank][2]
            ids[best_i : best_i + 2] = [new_id]
        out = tuple(ids)
        self._cache[word] = out
        return out

    def encode(self, text):
        words = text.split(" ")
        ids = []
        for wi, w in enumerate(words):
            if wi > 0:
                ids.append(32)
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
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="backslashreplace")
