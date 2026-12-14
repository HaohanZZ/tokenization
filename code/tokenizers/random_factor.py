"""Random-Factor 下界对照：同形状同大小，随机打乱 token -> (r, m, s) 映射。

意义（H4）：与 Tree-Factor 唯一差别是「映射是否有语义结构」。
若 Random ≈ Tree，说明收益来自因子化本身而非语义结构，H4 不成立。
"""
import random


class RandomFactor:
    def build(self, assign, seed=0):
        """assign: TreeFactor 的 {tid: (r, m, s)}。

        保持每个码本的使用频次分布不变，仅打乱 token 与码的配对。
        """
        rng = random.Random(seed)
        tids = list(assign.keys())
        rs = [assign[t][0] for t in tids]
        ms = [assign[t][1] for t in tids]
        ss = [assign[t][2] for t in tids]
        rng.shuffle(rs)
        rng.shuffle(ms)
        rng.shuffle(ss)
        return {t: (r, m, s) for t, r, m, s in zip(tids, rs, ms, ss)}
