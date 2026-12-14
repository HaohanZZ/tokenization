"""PQ-Factor：无监督乘积量化（PQ）切三码本——纯 numpy，无第三方依赖。

Phase 0 版本说明：
- token 向量 = 其 UTF-8 字节的「固定随机 embedding」的平均（seed=0）。
  局限：字节平均是弱表征；阶段 1 必须换成训练后的 embedding 重跑本模块。
- PQ：d=768 均分 k=3 段，每段 K-means（Lloyd，n_iter 轮），簇数与
  Tree-Factor 的实际码本大小完全一致（同形状同参数的对照要求，见 02）。
  OPQ/PCA 旋转未实现（阶段 1 前可加）。
- 输出结构同 tree_factor.build：(codebooks, assign)；
  码 = 簇索引（0..|C|-1），PQ 的 assign 无 <NONE>——每个 token 都有三码。
"""
import numpy as np


class PQFactor:
    def __init__(self, d=768, k=3, seed=0, n_iter=15):
        self.d = d
        self.k = k
        self.seed = seed
        self.n_iter = n_iter

    def _token_vectors(self, bpe):
        """token 向量 = 字节平均（固定随机字节 embedding）。"""
        rng = np.random.default_rng(self.seed)
        byte_emb = rng.standard_normal((256, self.d))
        byte_emb /= np.linalg.norm(byte_emb, axis=1, keepdims=True)
        ids = sorted(bpe.vocab)
        vecs = np.zeros((len(ids), self.d), dtype=np.float32)
        for i, tid in enumerate(ids):
            bs = np.frombuffer(bpe.vocab[tid], dtype=np.uint8)
            if len(bs):
                vecs[i] = byte_emb[bs].mean(axis=0)
        return ids, vecs

    def _kmeans(self, X, n_clusters):
        """Lloyd + forgy init；分块矩阵乘距离，返回簇索引数组。"""
        rng = np.random.default_rng(self.seed + n_clusters)
        n, dim = X.shape
        n_clusters = min(n_clusters, n)
        centers = X[rng.choice(n, size=n_clusters, replace=False)].copy()
        xx = (X * X).sum(axis=1, keepdims=True)  # (n,1)
        assign = np.zeros(n, dtype=np.int64)
        chunk = 256
        for _ in range(self.n_iter):
            dists = np.empty((n, n_clusters), dtype=np.float32)
            for j0 in range(0, n_clusters, chunk):
                C = centers[j0 : j0 + chunk]  # (c, dim)
                d2 = -2.0 * (X @ C.T) + xx + (C * C).sum(axis=1)
                dists[:, j0 : j0 + chunk] = d2
            new_assign = dists.argmin(axis=1)
            for j in range(n_clusters):
                members = X[new_assign == j]
                if len(members):
                    centers[j] = members.mean(axis=0)
            if (new_assign == assign).all():
                assign = new_assign
                break
            assign = new_assign
        return assign

    def build(self, bpe, tree_sizes):
        """tree_sizes: (n_r, n_m, n_s) —— 与 Tree-Factor 实际码本大小一致。

        返回 (codebooks, assign)：
          codebooks: {'R 词根': [(i, 'PQ-R{i}', 成员数)], 'M 形态': ..., 'S 表记': ...}
          assign: {tid: (r_cluster, m_cluster, s_cluster)}
        """
        n_r, n_m, n_s = tree_sizes
        ids, vecs = self._token_vectors(bpe)
        seg = self.d // self.k
        assert self.d % self.k == 0, f"d={self.d} 不能被 k={self.k} 整除"
        a_r = self._kmeans(vecs[:, 0:seg], n_r)
        a_m = self._kmeans(vecs[:, seg : 2 * seg], n_m)
        a_s = self._kmeans(vecs[:, 2 * seg : 3 * seg], n_s)
        sizes = (n_r, n_m, n_s)
        names = ("R 词根", "M 形态", "S 表记")
        assigns = (a_r, a_m, a_s)
        codebooks = {}
        for name, nc, a in zip(names, sizes, assigns):
            counts = np.bincount(a, minlength=nc)
            codebooks[name] = [(i, f"PQ-{name[0]}{i}", int(counts[i])) for i in range(nc)]
        assign = {tid: (int(a_r[i]), int(a_m[i]), int(a_s[i])) for i, tid in enumerate(ids)}
        return codebooks, assign
