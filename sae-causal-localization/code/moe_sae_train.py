"""实验三 EX05：MoE 激活上的 TopK SAE 训练与语义接地（全局 residual + per-expert）。

输入：/root/moe_work/moe_acts.npz（由 moe_router_analysis.py 生成）
      /mnt/moe_exp/token_to_lex_olmoe.json
      /root/models/OLMoE/tokenizer.json（仅用于解码 top tokens）
输出：/root/moe_work/moe_sae_grounding.json

训练一个小型 TopK SAE：
  pre = x @ W_enc + b_enc; acts = topk(pre, k); x_hat = acts @ W_dec + b_dec
  loss = MSE(x_hat, x)（输入按 RMS 归一化）
接地指标同实验二 ground_qwen：feature top-K=50 激活位置的语义类主导占比与 enrichment（vs 打乱类标签）。
"""
import argparse
import json
from pathlib import Path

import numpy as np


def build_sae(d_in, d_sae, k):
    import torch
    import torch.nn as nn

    class TopKSAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.d_in, self.d_sae, self.k = d_in, d_sae, k
            self.W_enc = nn.Parameter(torch.empty(d_in, d_sae))
            self.b_enc = nn.Parameter(torch.zeros(d_sae))
            self.W_dec = nn.Parameter(torch.empty(d_sae, d_in))
            self.b_dec = nn.Parameter(torch.zeros(d_in))
            nn.init.xavier_uniform_(self.W_enc)
            nn.init.xavier_uniform_(self.W_dec)

        def encode(self, x):
            pre = x @ self.W_enc + self.b_enc
            vals, idx = torch.topk(pre, self.k, dim=-1)
            vals = torch.relu(vals)
            acts = torch.zeros_like(pre).scatter_(1, idx, vals)
            return acts

        def forward(self, x):
            acts = self.encode(x)
            x_hat = acts @ self.W_dec + self.b_dec
            return x_hat, acts

    return TopKSAE().cuda()


def train_sae(X_np, d_sae, k, steps, batch, lr, seed=0, name="sae"):
    import torch
    import time
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    X = torch.tensor(X_np.astype(np.float32)).cuda()
    scale = float(X.pow(2).mean().sqrt().item()) + 1e-8
    X = X / scale
    N, d_in = X.shape
    sae = build_sae(d_in, d_sae, k)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, N, (min(batch, N),), device="cuda")
        xb = X[idx]
        xh, acts = sae(xb)
        loss = ((xh - xb) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % max(1, steps // 4) == 0:
            print(f"  [{name}] step {step+1}/{steps} mse={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
    with torch.no_grad():
        # full eval mse on subset
        idx = torch.randint(0, N, (min(4096, N),), device="cuda")
        xb = X[idx]; xh, _ = sae(xb)
        mse = float(((xh - xb) ** 2).mean().item())
        n_active = float((sae.encode(xb) > 0).sum(1).float().mean().item())
    del X
    torch.cuda.empty_cache()
    return sae, scale, {"train_mse": mse, "mean_l0": n_active, "n_samples": int(N), "d_in": int(d_in),
                        "d_sae": int(d_sae), "k": int(k), "steps": int(steps)}


def grounding_eval(sae, scale, X_np, classes, token_ids, tok, d_sae, k_pos=50, min_valid=20, seed=0, top_examples=8):
    """实验二同款 H-A 接地指标：feature top-K 激活位置（只计非 NONE 类）的类集中度与 enrichment。"""
    import torch
    import torch.nn.functional as F
    N, d_in = X_np.shape
    acts_list = []
    with torch.no_grad():
        for s in range(0, N, 2048):
            xb = torch.tensor(X_np[s:s + 2048].astype(np.float32) / scale).cuda()
            acts_list.append(sae.encode(xb).cpu().numpy().astype(np.float16))
    acts = np.concatenate(acts_list, 0)  # [N, d_sae] float16
    del acts_list
    cls = np.asarray(classes, dtype=np.int64)
    valid = cls != 0
    n_sem = int(valid.sum())
    if n_sem == 0:
        return {"error": "no semantic tokens"}
    # class prior over non-NONE positions
    uniq, counts = np.unique(cls[valid], return_counts=True)
    prior = np.zeros(int(max(uniq.max(), 1) + 1), dtype=np.float64)
    prior[uniq] = counts / counts.sum()
    n_classes = len(prior)
    # top-K positions per feature among valid tokens
    K = min(k_pos, n_sem)
    acts_v = acts[valid]                       # [n_sem, F]
    cls_v = cls[valid]
    # top-K via argpartition (float32)
    a32 = acts_v.astype(np.float32)
    # mask rows with zero activation
    idx = np.argpartition(a32, -K, axis=0)[-K:, :]  # [K, F]
    vals = np.take_along_axis(a32, idx, axis=0)
    cls_top = np.take_along_axis(cls_v[:, None].repeat(d_sae, axis=1), idx, axis=0)  # [K,F]
    # eligible: at least min_valid nonzero activations among top-K
    n_active_top = (vals > 0).sum(0)
    eligible = n_active_top >= min_valid
    dom_share = np.zeros(d_sae); dom_cls = np.zeros(d_sae, dtype=np.int64); enr = np.zeros(d_sae)
    for f in np.where(eligible)[0]:
        m = vals[:, f] > 0
        cc = cls_top[m, f]
        bc = np.bincount(cc, minlength=n_classes)
        d = int(bc.argmax())
        dom_cls[f] = d
        dom_share[f] = bc[d] / max(1, len(cc))
        enr[f] = dom_share[f] / max(prior[d], 1e-12)

    def enr_from_cls(cls_mat):
        out_share = np.zeros(d_sae); out_cls = np.zeros(d_sae, dtype=np.int64); out_enr = np.zeros(d_sae)
        for f in np.where(eligible)[0]:
            m = vals[:, f] > 0
            cc = cls_mat[m, f].astype(np.int64)
            bc = np.bincount(cc, minlength=n_classes)
            d = int(bc.argmax()); out_cls[f] = d; out_share[f] = bc[d] / max(1, len(cc))
            out_enr[f] = out_share[f] / max(prior[d], 1e-12)
        return out_share, out_cls, out_enr

    rng = np.random.default_rng(seed)
    # 正确对照：全局打乱语义 token 的类标签（同实验二 ground_qwen），再重算同一批 top-K 位置的富集度
    sh_cls_v = cls_v[rng.permutation(n_sem)]
    cls_top_sh = np.take_along_axis(sh_cls_v[:, None].repeat(d_sae, axis=1), idx, axis=0)
    sh_share, _, sh_enr = enr_from_cls(cls_top_sh)

    e = eligible
    rep = {
        "n_samples": int(N), "n_semantic_tokens": n_sem,
        "n_eligible_features": int(e.sum()), "mean_l0": float((acts > 0).sum(1).mean()),
        "dom_share_mean": float(dom_share[e].mean()) if e.any() else 0.0,
        "enrichment_mean": float(enr[e].mean()) if e.any() else 0.0,
        "enrichment_shuffled_mean": float(sh_enr[e].mean()) if e.any() else 0.0,
        "enrichment_p90": float(np.percentile(enr[e], 90)) if e.any() else 0.0,
        "enrichment_shuffled_p90": float(np.percentile(sh_enr[e], 90)) if e.any() else 0.0,
    }
    rep["ratio"] = rep["enrichment_mean"] / max(1e-12, rep["enrichment_shuffled_mean"])
    # top examples (decode top tokens)
    topf = np.where(e)[0][np.argsort(-enr[e])[:top_examples]]
    tops = []
    for f in topf:
        m = np.where((vals[:, f] > 0))[0]
        order = np.argsort(-vals[m, f])
        tids = token_ids[valid][idx[m[order[:5]], f]]
        toks = [tok.decode([int(t)]) for t in tids] if tok is not None else [int(t) for t in tids]
        cname = None
        # id_to_lex provided by caller? store id only; translate later with lex mapping? use classes labels as ids
        tops.append({"feature": int(f), "class_id": int(dom_cls[f]),
                     "dom_share": float(dom_share[f]), "enrichment": float(enr[f]),
                     "top_tokens": toks})
    rep["top_examples"] = tops
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default="/root/moe_work/moe_acts.npz")
    ap.add_argument("--lex", default="/mnt/moe_exp/token_to_lex_olmoe.json")
    ap.add_argument("--model_dir", default="/root/models/OLMoE")
    ap.add_argument("--out", default="/root/moe_work/moe_sae_grounding.json")
    ap.add_argument("--d_sae_global", type=int, default=16384)
    ap.add_argument("--k_global", type=int, default=50)
    ap.add_argument("--steps_global", type=int, default=1500)
    ap.add_argument("--d_sae_expert", type=int, default=8192)
    ap.add_argument("--k_expert", type=int, default=32)
    ap.add_argument("--steps_expert", type=int, default=800)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    lex = json.loads(Path(args.lex).read_text(encoding="utf-8"))
    id_to_lex = {v: k for k, v in lex["lexname_to_id"].items()}
    token_to_lex = {int(k): v for k, v in lex["token_to_lex"].items()}
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    data = np.load(args.acts, allow_pickle=False)
    out = {"meta": {"model": "allenai/OLMoE-1B-7B-0924", "lex": Path(args.lex).name,
                    "sae_layer": int(data["sae_layer"][0]),
                    "top_experts": [int(x) for x in data["top_experts"]],
                    "sae": {"global": {"d_sae": args.d_sae_global, "k": args.k_global, "steps": args.steps_global},
                            "expert": {"d_sae": args.d_sae_expert, "k": args.k_expert, "steps": args.steps_expert},
                            "seed": args.seed}},
           "global": {}, "experts": {}}

    # global residual SAE (sae_layer residual)
    X = data["resid"].astype(np.float32)
    cls = data["classes"]
    tids = data["token_ids"]
    print("=== train global residual SAE ===", flush=True)
    sae, scale, tr = train_sae(X, args.d_sae_global, args.k_global, args.steps_global, args.batch, 1e-3, args.seed, "global")
    rep = grounding_eval(sae, scale, X, cls, tids, tok, args.d_sae_global, seed=args.seed)
    rep["train"] = tr
    # translate class ids to names in top examples
    for ex in rep.get("top_examples", []):
        ex["class"] = id_to_lex.get(int(ex["class_id"]), str(ex["class_id"]))
    out["global"] = rep
    print("global grounding:", {k: rep[k] for k in ("n_samples", "n_semantic_tokens", "n_eligible_features", "enrichment_mean", "enrichment_shuffled_mean", "ratio")}, flush=True)
    # save global SAE checkpoint (for optional causal patching)
    import torch
    torch.save({"state_dict": sae.state_dict(), "scale": scale, "d_sae": args.d_sae_global,
                "k": args.k_global, "sae_layer": int(data["sae_layer"][0])},
               "/root/moe_work/global_sae.pt")
    del sae
    torch.cuda.empty_cache()

    # per-expert SAEs (output vectors + input vectors)
    out["experts_in"] = {}
    for e in [int(x) for x in data["top_experts"]]:
        key = f"ex{e}_y"
        if key not in data:
            continue
        clse = data[f"ex{e}_cls"]
        te = data[f"ex{e}_tok"]
        for rep_kind, X_src in (("experts", data[key]), ("experts_in", data["moe_input"][data[f"ex{e}_pos"]])):
            Xe = X_src.astype(np.float32)
            tag = "ex{}".format(e) if rep_kind == "experts" else "ex{}_in".format(e)
            print(f"=== train {tag} SAE (n={len(Xe)}) ===", flush=True)
            sae, scale, tr = train_sae(Xe, args.d_sae_expert, args.k_expert, args.steps_expert, args.batch, 1e-3, args.seed + e, tag)
            rep = grounding_eval(sae, scale, Xe, clse, te, tok, args.d_sae_expert, seed=args.seed + e)
            rep["train"] = tr
            for ex in rep.get("top_examples", []):
                ex["class"] = id_to_lex.get(int(ex["class_id"]), str(ex["class_id"]))
            out[rep_kind][str(e)] = rep
            print(f"{tag} grounding:", {k: rep[k] for k in ("n_samples", "n_semantic_tokens", "n_eligible_features", "enrichment_mean", "enrichment_shuffled_mean", "ratio")}, flush=True)
            del sae
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", args.out, flush=True)


if __name__ == "__main__":
    main()
