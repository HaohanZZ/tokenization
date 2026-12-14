"""共享 decoder LM（Llama 风格），支持多码本因子化 embedding + 组合方式。

变体（唯一自变量 = token 的表示结构）：
- bpe      : 标准 nn.Embedding(V,d) + 绑定权重输出头
- tree/pq/random : 三码本加性（词根/形态/表记），maps 旧格式 r_map/m_map/s_map/sizes
- mul      : 三码本 Hadamard，复用 tree 的 maps（(1+x) 连乘，NONE 码≈恒等）
- multi    : 四码本加性（前缀/词根/后缀/表记），maps 新格式 names/maps/sizes
- semantic : 四码本加性（词根/形态/表记/语义类），maps 新格式 names/maps/sizes

组合方式：
- add：e = Σ E_k[m_k]，logits = Σ W_k h[.., m_k]（NONE 码中性 = 0 向量）
- mul：e = E_0[m_0] ∘ Π (1 + E_k[m_k])（NONE 码中性 = 1，即 (1+0)=1）

模型其余部分（层数、宽度、位置编码、注意力、优化器）各变体完全一致。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)  # SwiGLU

    def forward(self, x):
        B, T, C = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
                   for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(a)
        h = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x


class Factorized(nn.Module):
    """K 个码本，每个码本一个 embedding 表 + 一个输出头；组合方式 add / mul。"""

    def __init__(self, sizes, d, compose, neutral=None):
        super().__init__()
        assert compose in ("add", "mul")
        self.compose = compose
        self.embs = nn.ModuleList([nn.Embedding(s, d) for s in sizes])
        self.heads = nn.ModuleList([nn.Linear(d, s, bias=False) for s in sizes])
        for i, e in enumerate(self.embs):
            nn.init.normal_(e.weight, std=0.02)
            # mul 的 (1+x) 形式下，NONE 码（index 0）应≈恒等 → 零初始化
            if compose == "mul" and neutral is not None and i < len(neutral) and neutral[i]:
                nn.init.zeros_(e.weight[0])

    def embed(self, map_list):
        if self.compose == "add":
            e = None
            for emb, m in zip(self.embs, map_list):
                v = emb(m)
                e = v if e is None else e + v
            return e
        # mul：NONE 码（index 0）在 (1+x) 形式下近似恒等
        e = self.embs[0](map_list[0])
        for emb, m in zip(self.embs[1:], map_list[1:]):
            e = e * (1.0 + emb(m))
        return e

    def logits(self, h, map_list):
        # 输出头始终加性：乘法会放大 logits、梯度不稳。
        # mul 变体的差异只在 embedding 的 Hadamard 组合上。
        lg = None
        for head, m in zip(self.heads, map_list):
            v = head(h)[..., m]
            lg = v if lg is None else lg + v
        return lg


def resolve_maps(maps):
    """把 maps 统一成 (list_of_(V,)tensors, list_of_sizes, list_of_names)。兼容新旧格式。"""
    if isinstance(maps, dict) and "maps" in maps:
        return maps["maps"], list(maps["sizes"]), maps.get("names")
    return [maps["r_map"], maps["m_map"], maps["s_map"]], list(maps["sizes"]), ["R", "M", "S"]


class LM(nn.Module):
    def __init__(self, vocab_size, variant, d=512, n_layers=8, n_heads=8,
                 d_ff=2048, max_seq=512, maps=None, compose=None):
        super().__init__()
        self.variant = variant
        self.vocab_size = vocab_size
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(vocab_size, d) if variant == "bpe" else None
        self.pos_emb = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d)

        if variant == "bpe":
            self.head = nn.Linear(d, vocab_size, bias=False)
            self.head.weight = self.tok_emb.weight  # tied
            nn.init.normal_(self.tok_emb.weight, std=0.02)
            self.factorized = None
            self._maps = None
        else:
            if compose is None:
                compose = "mul" if variant == "mul" else "add"
            map_list, sizes, names = resolve_maps(maps)
            names = names or ["R", "M", "S"]
            neutral = [n != "R" for n in names]  # 非词根码本的 index 0 是 NONE
            self.factorized = Factorized(sizes, d, compose, neutral=neutral)
            self.register_buffer("maps0", map_list[0].long(), persistent=False)
            self.register_buffer("maps1", map_list[1].long(), persistent=False)
            self.register_buffer("maps2", map_list[2].long(), persistent=False)
            if len(map_list) > 3:
                self.register_buffer("maps3", map_list[3].long(), persistent=False)
            # 只存名字，前向时动态取 buffer —— .to(device) 后仍指向正确设备
            self._map_names = [f"maps{i}" for i in range(len(map_list))]

        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def _maps_now(self):
        return [getattr(self, n) for n in self._map_names]

    def embed(self, ids):
        if self.variant == "bpe":
            return self.tok_emb(ids)
        return self.factorized.embed([m[ids] for m in self._maps_now()])

    def logits(self, h):
        if self.variant == "bpe":
            return self.head(h)
        return self.factorized.logits(h, self._maps_now())

    def forward(self, ids, targets=None):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        x = self.embed(ids) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm(x)
        logits = self.logits(h)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return loss, logits

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def load_compat(model, state_dict):
    """兼容旧版 checkpoint（emb_r/emb_m/emb_s/head_r/...）与新版（factorized.embs.i）。"""
    if model.variant == "bpe" or any(k.startswith("factorized.") for k in state_dict):
        model.load_state_dict(state_dict)
        return
    mapping = {
        "emb_r": "factorized.embs.0", "emb_m": "factorized.embs.1", "emb_s": "factorized.embs.2",
        "head_r": "factorized.heads.0", "head_m": "factorized.heads.1", "head_s": "factorized.heads.2",
    }
    new = {}
    for k, v in state_dict.items():
        for old, pre in mapping.items():
            if k.startswith(old + "."):
                k = pre + k[len(old):]
                break
        new[k] = v
    model.load_state_dict(new)
