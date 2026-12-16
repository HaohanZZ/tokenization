# EX04 · 2026-12-15 · 跨 prompt activation patching（H-C 补强）

## 目的

用标准 activation patching 检验「layer14 隐藏状态 / 语义类 SAE 特征」是否是事实题答案的因果载体。

## 配置

- 模型 Qwen3-1.7B-Base；SAE layer14（TopK k=50）
- 50 条模型答对的首都题（France→Paris 等），循环配对（recipient i, donor i+1）
- 残差 patch 层扫描 L∈{0,4,8,12,14,16,20,24,27}，位置 last(-1) / prelast(-2)
- SAE 子集 patch 固定在 **L14_prelast**（SAE 对应层）：all union / class(noun.location) / random / func

## 结果

### 1) 残差 patching（flip-to-donor 率）

| 层 | prelast | last |
|---|---:|---:|
| 0 | 0.94 | 0.00 |
| 4 | **0.98** | 0.00 |
| 8 | 0.96 | 0.00 |
| 12 | 0.92 | 0.00 |
| 14 | 0.92 | 0.00 |
| 16 | 0.88 | 0.00 |
| 20 | 0.00 | 0.64 |
| 24 | 0.00 | **0.98** |
| 27 | 0.00 | 0.00 |

解读：答案信息在**实体 token 位**（prelast），自低层就存在并保持到 ~L16；到 L20–24 转移到预测位（last）后起作用。

### 2) SAE 特征子集 patching（L14_prelast，n=50）

| 子集 | flip | flip rate |
|---|---:|---:|
| all（union 活跃特征） | 33/50 | **0.66** |
| class（noun.location 类特征） | 0 | **0.00** |
| random（同数量随机） | 2/50 | 0.04 |
| func（FUNC 类） | 6/50 | 0.12 |

## 结论

- **P1（层/位置定位）成立**：layer14 实体位的残差携带答案的因果信息（全量 patch 92% 翻转）；答案信号在 L0–16 的实体位、L20–24 的预测位。
- **P2（类特征贡献）不成立**：SAE 活跃特征 union 能解释 66% 翻转（≈全量的 72%），但**按语义类（noun.location）筛选出的特征完全不能**（0/50），随机 4%、FUNC 12%。
- **H-C 维持「不支持」**：语义类对齐的特征不是答案交换的因果载体；答案信息由其他（非单一语义类）特征携带。

## 异常 / 坑

- 首版用 layer4 best 层却拿 layer14 SAE 做特征子集 patch → 0/50；固定到 L14_prelast 才有效（SAE 与层必须匹配）。
- donor/recipient 序列长度可能不同，位置按“从末尾偏移”对齐（last/prelast）。

## 下一步

- 线 ③ WSD/LLM 语义表补全（EX06）
- 线 ② MoE 扩展（需更大 GPU，待用户确认租用）

---

## 补充：跨类 pair（location ↔ attribute/animal/quantity/state/time）+ top-diff 特征

- 35 对跨类 pair（recipient=capital→noun.location；donor=blue/green/right/puppy/kitten/four/cold/night/small）
- L14_prelast 结果：

| 方法 | flip-to-donor |
|---|---:|
| 残差 patch | 14/35 = 0.40 |
| SAE all_union | 12/35 = 0.34 |
| top-diff（|Δact| 前 20 特征） | 10/35 = 0.29 |
| rec_cls（noun.location 特征） | 2/35 = 0.06 |
| **donor_cls（donor 答案类特征）** | **0/18 = 0.00** |
| random | 0/35 = 0.00 |

- top-diff 特征（前 20）的语义类分布（全部 pair 累计）：FUNC 284、noun.location 224、noun.person 68、noun.communication 40、noun.artifact 16、noun.time 14、noun.group 13、noun.substance 9……

**结论**：跨类 patch 同样显示——全量残差/全部活跃特征/大差异特征能转移部分答案；但**任何按语义类筛选的子集（donor_cls 0%、rec_cls 6%）都不携带交换信号**；大差异特征以 FUNC 与 recipient 类为主。**H-C「语义类不是决策因果载体」的结论在跨类 pair 上再次成立**。
