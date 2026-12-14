# EX03 · 2026-12-13 · 阶段 0：PQ-Factor 实现与对账

## 目的 / 假设

- 实现 PQ-Factor（无监督乘积量化三码本），完成阶段 0 的**四变体 tokenizer 层全就绪**（BPE / Tree / PQ / Random）。
- 对账：PQ 码本大小必须与 Tree-Factor v0.3 完全一致（同形状同参数），并检查「无监督码本无语义」的预期是否为阶段 1 的 H4 设好对照基线。

## 配置（可复现）

- 代码：`exp/tokenizers/pq_factor.py`（纯 numpy：字节平均向量 + Lloyd K-means 分块矩阵乘）、`exp/run_phase0_pq.py`
- PQ 参数：d=768，k=3 段（各 256 维），n_iter=15，seed=0；**token 向量 = UTF-8 字节的固定随机 embedding 平均（弱表征，阶段 1 换训练后 embedding 重跑）**
- 语料/BPE/Tree 配置与 EX02 相同（F:/fmf-data/text/en-50mb.txt，vocab 8192，min_head_freq=50）

## 结果

| 检查项 | 结果 |
|---|---|
| 码本大小一致 | R=6370, M=4, S=3，与 Tree v0.3 **完全一致** ✓（构建 9s） |
| PQ-M 段簇内容 | M0: {and, a, in, is, that, with, I, as, it, was}；M1: {will, all, also, like, only, well, help…}；M2: {the, The, are, be, have, we…}；M3: {to, of, for, on, you, or, from…} —— **字母分布簇，无语义**（预期内） |
| Tree 词缀 × PQ 簇列联表 | ed→M2 133/200；er→M2 99/132；ing→M0 160/196；ly→M1 57/88 —— **非均匀** |
| Random 对照（PQ assign） | 同 R 簇 2/8192 ✓ |

### 重要发现：字节平均 PQ 也有「表面结构」

列联表非均匀的原因是**字节平均是无序的词袋**：`walked/talked` 共享 `{e,d}` 等字母分布，`ing` 词共享 `{i,n,g}`，所以按字母分布聚类的 PQ 与形态词缀有弱相关。这不是语义对齐，但说明：

- **「无监督 PQ」≠「无任何结构」**——它携带字母分布结构。
- 因此 **H4 的 Random-Factor 对照不可省略**：只有随机打乱能真正消除一切结构，把「语义结构」的贡献与「任意结构（含字母分布）」的贡献分开。这修正了「PQ 就是无语义下界」的直觉——PQ 是「无监督对照」，Random 才是「下界」。

## 结论

- **PQ-Factor 实现完成，四变体 tokenizer 层全部就绪**（阶段 0 收尾完成）。
- PQ 的 M 段簇无语义（字母分布簇），为阶段 1 的 H4 提供对照基线；同时记录「字节平均 PQ 有字母分布结构」这一发现，阶段 1 换训练后 embedding 重跑本模块。

## 下一步

1. **阶段 1 前置条件**：训练算力（torch + GPU 或云端）——待与负责人确认。
2. 阶段 1：100M 模型四变体训练（01、02 文档），检验 H1/H3/H4。
3. PQ 增强（阶段 1 时）：OPQ/PCA 旋转 + 训练后 embedding 向量。

## 可视化

- 无（本节点为实现性收尾，非假设判定/汇报节点；阶段 1 完成后一并可视化四变体对照）。
