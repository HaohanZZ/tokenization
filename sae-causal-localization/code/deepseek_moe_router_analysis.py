"""DeepSeek-V2-Lite（DeepSeekMoE，16B 总参 / 2.4B 激活）router 语义分析。

- 模型：/root/models/DeepSeekV2Lite（config: 27 层，hidden=2048，64 routed experts，2 shared experts，
  top-6 routed experts，first_k_dense_replace=1，vocab=102400，MLA attention）
- 加载：bitsandbytes 4-bit（NF4）以适配 A4000 16GB；router gate 在本实现中是原始 Parameter（F.linear），
  不经过 bnb 量化，因此路由 logits 保持原始精度；但 hidden states 来自 4-bit 模型，结果需注明量化近似。
- 语义表：/mnt/moe_exp/token_to_lex_deepseek_v2lite.json（整词 + FUNC，47 类；覆盖 42,293 词）
- 语料：/mnt/en-1.9gb.txt.gz 前 n_tokens 个 token
- 指标：模型路由层（layers 1..26）top-1 expert vs 语义类 NMI（vs 打乱类标签）、
  专家身份预测语义类 5 折准确率（vs 多数类基线）、专家负载/top 语义类。
- 输出：/root/moe_work/deepseek_router_analysis.json
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np


def load_token_ids(tok, corpus, n_tokens):
    ids = []
    opener = gzip.open if str(corpus).endswith(".gz") else open
    with opener(corpus, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) >= n_tokens + 1024:
                break
    return ids[:n_tokens]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/models/DeepSeekV2Lite")
    ap.add_argument("--lex", default="/mnt/moe_exp/token_to_lex_deepseek_v2lite.json")
    ap.add_argument("--corpus", default="/mnt/en-1.9gb.txt.gz")
    ap.add_argument("--n_tokens", type=int, default=50000)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--out", default="/root/moe_work/deepseek_router_analysis.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from sklearn.metrics import normalized_mutual_info_score

    torch.manual_seed(0)
    lex = json.loads(Path(args.lex).read_text(encoding="utf-8"))
    token_to_lex = {int(k): v for k, v in lex["token_to_lex"].items()}
    id_to_lex = {v: k for k, v in lex["lexname_to_id"].items()}
    n_classes = len(lex["lexname_to_id"])

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = load_token_ids(tok, args.corpus, args.n_tokens)
    N = len(ids)
    print(f"corpus token ids={N}", flush=True)

    t0 = time.time()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map="cuda:0",
        low_cpu_mem_usage=True, use_kernels=False)
    model.eval()
    try:
        model.config._experts_implementation = "eager"
    except Exception as e:
        print("warn experts impl:", e, flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_experts = cfg.n_routed_experts
    top_k = cfg.num_experts_per_tok
    first_dense = cfg.first_k_dense_replace
    print(f"model loaded in {time.time()-t0:.1f}s layers={n_layers} routed_experts={n_experts} shared={cfg.n_shared_experts} top_k={top_k} first_dense={first_dense}", flush=True)

    # hooks on gate of MoE layers (layer >= first_dense)
    captured = {}
    hooks = []
    for L in range(first_dense, n_layers):
        gate = model.model.layers[L].mlp.gate

        def make_hook(L):
            def hook(module, inputs, output):
                # DeepseekV2TopkRouter returns (router_logits, topk_weights, topk_indices)
                captured[L] = output[2].detach().cpu()
            return hook

        hooks.append(gate.register_forward_hook(make_hook(L)))

    gate_top1 = np.full((N, n_layers), 255, dtype=np.uint8)
    moons = LAYERS = list(range(first_dense, n_layers))
    pos = 0
    with torch.no_grad():
        for start in range(0, N, args.seq_len):
            seg = ids[start:start + args.seq_len]
            T = len(seg)
            x = torch.tensor([seg], dtype=torch.long, device="cuda")
            _ = model(input_ids=x, use_cache=False)
            for L in LAYERS:
                gate_top1[start:start + T, L] = captured[L][:, 0].numpy().astype(np.uint8)
            captured.clear()
            pos += T
            if (start // args.seq_len) % 10 == 0:
                print(f"forward {pos}/{N} ({time.time()-t0:.1f}s)", flush=True)
    for h in hooks:
        h.remove()
    print(f"forward done in {time.time()-t0:.1f}s", flush=True)

    cls_all = np.array([token_to_lex.get(int(t), 0) for t in ids], dtype=np.int16)
    valid = cls_all != 0
    cls_v = cls_all[valid].astype(np.int64)
    n_valid = int(valid.sum())
    rng = np.random.default_rng(0)
    sh_cls = cls_v[rng.permutation(n_valid)]

    def accuracy_cv(cls_labels, experts, n_folds=5):
        n = len(cls_labels)
        idx = np.random.default_rng(0).permutation(n)
        folds = np.array_split(idx, n_folds)
        majority = np.bincount(cls_labels).argmax()
        accs = []
        for k in range(n_folds):
            va = folds[k]; tr = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            pred_map = {}
            for e in np.unique(experts[tr]):
                cc = cls_labels[tr][experts[tr] == e]
                pred_map[int(e)] = int(np.bincount(cc).argmax())
            pred = np.array([pred_map.get(int(e), majority) for e in experts[va]])
            accs.append(float((pred == cls_labels[va]).mean()))
        base = float((cls_labels[va] == majority).mean())
        return float(np.mean(accs)), float(np.std(accs)), base

    out = {"n_tokens": int(N), "n_semantic_tokens": n_valid, "n_classes": n_classes,
           "n_layers": n_layers, "n_moe_layers": len(LAYERS), "n_routed_experts": n_experts,
           "n_shared_experts": cfg.n_shared_experts, "top_k": top_k,
           "first_k_dense_replace": first_dense, "quantization": "4-bit NF4 (bnb); router gate weight remains fp32/bf16 Parameter",
           "layers": {}}
    for L in LAYERS:
        e = gate_top1[valid, L].astype(np.int64)
        nmi = float(normalized_mutual_info_score(cls_v, e))
        nmi_sh = float(normalized_mutual_info_score(sh_cls, e))
        acc, acc_sd, base = accuracy_cv(cls_v, e)
        acc_sh, _, base_sh = accuracy_cv(sh_cls, e)
        loads = np.bincount(e, minlength=n_experts)
        top_classes = {}
        for ex in np.argsort(-loads)[:5]:
            if loads[ex] == 0:
                continue
            cc = cls_v[e == ex]
            top = np.bincount(cc, minlength=n_classes).argmax()
            top_classes[str(int(ex))] = {
                "load_share": float(loads[ex] / max(1, len(e))),
                "top_class": id_to_lex.get(int(top), str(int(top))),
                "top_class_share": float((cc == top).mean()),
            }
        out["layers"][str(L)] = {
            "nmi": nmi, "nmi_shuffled": nmi_sh,
            "expert_predict_class_acc": acc, "acc_std": acc_sd, "majority_baseline": base,
            "acc_shuffled_labels": acc_sh, "majority_baseline_shuffled": base_sh,
            "top_experts": top_classes,
            "expert_load_max_share": float(loads.max() / max(1, len(e))),
            "expert_load_min_share": float(loads.min() / max(1, len(e))),
        }
        print(f"L{L:>2} NMI={nmi:.4f} (shuf {nmi_sh:.4f}) acc={acc:.3f}+-{acc_sd:.3f} base={base:.3f} maxload={loads.max()/max(1,len(e)):.3f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", args.out, flush=True)


if __name__ == "__main__":
    main()
