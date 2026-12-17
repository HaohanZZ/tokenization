"""MoE 扩展（实验三 EX05）：OLMoE-1B-7B-0924 router 语义分析 + 激活抽取。

- 模型：/root/models/OLMoE (OLMoE-1B-7B-0924: 16 layers, 64 experts, top-8, hidden 2048)
- 语义表：/mnt/moe_exp/token_to_lex_olmoe.json（整词 + FUNC，47 类）
- 语料：/mnt/en-1.9gb.txt.gz（流式读取前 n_tokens 个 token）
- 分析：每层 top-1 expert 与语义类的 NMI（vs 打乱类标签）、专家预测类别的 5 折准确率、
        专家负载/top 语义类；在 sae_layer 层保存 residual、MoE 输入、router top-8 权重/索引、
        以及被选中 expert（路由负载最高的 top_experts 个）的输出向量，供 SAE 训练与接地。

输出：
  /root/moe_work/moe_router_analysis.json
  /root/moe_work/moe_acts.npz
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
    ap.add_argument("--model", default="/root/models/OLMoE")
    ap.add_argument("--lex", default="/mnt/moe_exp/token_to_lex_olmoe.json")
    ap.add_argument("--corpus", default="/mnt/en-1.9gb.txt.gz")
    ap.add_argument("--n_tokens", type=int, default=50000)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--sae_layer", type=int, default=8)
    ap.add_argument("--top_experts", type=int, default=4)
    ap.add_argument("--work_dir", default="/root/moe_work")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from sklearn.metrics import normalized_mutual_info_score

    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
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
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True,
        use_kernels=False)
    model.eval()
    # transformers 5.x 的 MoE 自动 dispatch 在 torch 2.6 上会访问不存在的设备属性；强制走原始 eager experts forward
    try:
        model.config._experts_implementation = "eager"
    except Exception as e:
        print("warn setting experts_implementation:", e, flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_experts = cfg.num_local_experts if hasattr(cfg, "num_local_experts") else cfg.num_experts
    top_k = cfg.num_experts_per_tok
    print(f"model loaded in {time.time()-t0:.1f}s layers={n_layers} experts={n_experts} top_k={top_k}", flush=True)

    # hooks
    captured = {}
    hooks = []
    for L in range(n_layers):
        gate = model.model.layers[L].mlp.gate

        def make_gate(L):
            def hook(module, inputs, output):
                captured.setdefault("gate_idx", {})[L] = output[2].detach().cpu()
                captured.setdefault("gate_w", {})[L] = output[1].detach().cpu()
            return hook

        hooks.append(gate.register_forward_hook(make_gate(L)))

    layer_sae = model.model.layers[args.sae_layer]

    def mlp_pre(module, inputs):
        captured["moe_input"] = inputs[0].detach().cpu()

    def layer_post(module, inputs, output):
        t = output[0] if isinstance(output, tuple) else output
        captured["resid"] = t.detach().cpu()

    hooks.append(layer_sae.mlp.register_forward_pre_hook(mlp_pre))
    hooks.append(layer_sae.register_forward_hook(layer_post))

    gate_top1 = np.zeros((N, n_layers), dtype=np.uint8)
    resid_all = np.zeros((N, cfg.hidden_size), dtype=np.float16)
    moe_input_all = np.zeros((N, cfg.hidden_size), dtype=np.float16)
    top_idx_all = np.zeros((N, top_k), dtype=np.uint8)
    top_w_all = np.zeros((N, top_k), dtype=np.float16)
    cls_all = np.zeros(N, dtype=np.int16)

    pos = 0
    with torch.no_grad():
        for start in range(0, N, args.seq_len):
            seg = ids[start:start + args.seq_len]
            T = len(seg)
            x = torch.tensor([seg], dtype=torch.long, device="cuda")
            _ = model(input_ids=x, use_cache=False)
            for L in range(n_layers):
                gate_top1[start:start + T, L] = captured["gate_idx"][L][:, 0].numpy().astype(np.uint8)
            top_idx_all[start:start + T] = captured["gate_idx"][args.sae_layer].numpy().astype(np.uint8)
            top_w_all[start:start + T] = captured["gate_w"][args.sae_layer].float().numpy().astype(np.float16)
            moe_input_all[start:start + T] = captured["moe_input"][0].float().numpy().astype(np.float16)
            resid_all[start:start + T] = captured["resid"][0].float().numpy().astype(np.float16)
            cls_all[start:start + T] = [token_to_lex.get(int(t), 0) for t in seg]
            pos += T
            if (start // args.seq_len) % 20 == 0:
                print(f"forward {pos}/{N}", flush=True)
            captured.clear()
    print(f"forward done in {time.time()-t0:.1f}s", flush=True)

    # ---------------- router semantic analysis ----------------
    valid = cls_all != 0
    cls_v = cls_all[valid].astype(np.int64)
    n_valid = int(valid.sum())
    rng = np.random.default_rng(0)
    sh_cls = cls_v[rng.permutation(n_valid)]

    def accuracy_cv(cls_labels, experts, n_folds=5):
        """利用 expert(top-1) 预测语义类的 5 折准确率；返回 (acc_mean, acc_std, majority)."""
        n = len(cls_labels)
        idx = np.random.default_rng(0).permutation(n)
        folds = np.array_split(idx, n_folds)
        majority = np.bincount(cls_labels).argmax()
        accs = []
        for k in range(n_folds):
            va = folds[k]; tr = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            # 每个 expert 在 train 上的多数类
            pred_map = {}
            for e in np.unique(experts[tr]):
                cc = cls_labels[tr][experts[tr] == e]
                pred_map[int(e)] = int(np.bincount(cc).argmax())
            pred = np.array([pred_map.get(int(e), majority) for e in experts[va]])
            accs.append(float((pred == cls_labels[va]).mean()))
        base = float((cls_labels[va] == majority).mean())
        return float(np.mean(accs)), float(np.std(accs)), base

    router = {"n_tokens": int(N), "n_semantic_tokens": n_valid, "n_classes": n_classes,
              "n_layers": n_layers, "n_experts": n_experts, "top_k": top_k,
              "sae_layer": args.sae_layer, "layers": {}}
    for L in range(n_layers):
        e = gate_top1[valid, L].astype(np.int64)
        nmi = float(normalized_mutual_info_score(cls_v, e))
        nmi_sh = float(normalized_mutual_info_score(sh_cls, e))
        acc, acc_sd, base = accuracy_cv(cls_v, e)
        acc_sh, _, base_sh = accuracy_cv(sh_cls, e)
        # expert load + top class per expert（仅统计被使用到的专家）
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
        router["layers"][str(L)] = {
            "nmi": nmi, "nmi_shuffled": nmi_sh,
            "expert_predict_class_acc": acc, "acc_std": acc_sd, "majority_baseline": base,
            "acc_shuffled_labels": acc_sh, "majority_baseline_shuffled": base_sh,
            "top_experts": top_classes,
        }
        print(f"L{L:>2} NMI={nmi:.4f} (shuf {nmi_sh:.4f}) acc={acc:.3f}+-{acc_sd:.3f} base={base:.3f} shuf_acc={acc_sh:.3f}", flush=True)

    # ---------------- per-expert activations at sae_layer ----------------
    loads8 = np.bincount(top_idx_all.reshape(-1), minlength=n_experts)
    top_experts = [int(x) for x in np.argsort(-loads8)[:args.top_experts]]
    print("top experts at layer", args.sae_layer, top_experts, "loads:", [int(loads8[e]) for e in top_experts], flush=True)
    experts_mod = layer_sae.mlp.experts
    ex_out = {}
    for e in top_experts:
        pos_e = np.where((top_idx_all == e).any(axis=1))[0]
        if len(pos_e) == 0:
            continue
        ys = []
        chunk = 2048
        with torch.no_grad():
            for s in range(0, len(pos_e), chunk):
                idx = pos_e[s:s + chunk]
                x = torch.tensor(moe_input_all[idx], dtype=torch.bfloat16, device="cuda")
                gate_up = experts_mod.gate_up_proj[e]
                down = experts_mod.down_proj[e]
                gu = x @ gate_up.T
                g, u = gu.chunk(2, dim=-1)
                h = F.silu(g) * u
                y = h @ down.T
                ys.append(y.float().cpu().numpy().astype(np.float16))
        y_all = np.concatenate(ys, 0)
        ex_out[e] = {"y": y_all, "pos": pos_e.astype(np.int32),
                     "cls": cls_all[pos_e].astype(np.int16),
                     "tok_ids": np.array([ids[i] for i in pos_e], dtype=np.int32)}
        print(f"expert {e}: assignments={len(pos_e)} y={y_all.shape}", flush=True)

    # save activations
    save_dict = {
        "resid": resid_all, "moe_input": moe_input_all, "classes": cls_all,
        "token_ids": np.array(ids, dtype=np.int32),
        "gate_top1": gate_top1, "top_idx": top_idx_all, "top_w": top_w_all,
        "sae_layer": np.array([args.sae_layer]),
        "top_experts": np.array(top_experts, dtype=np.int64),
    }
    for e, d in ex_out.items():
        save_dict[f"ex{e}_y"] = d["y"]
        save_dict[f"ex{e}_pos"] = d["pos"]
        save_dict[f"ex{e}_cls"] = d["cls"]
        save_dict[f"ex{e}_tok"] = d["tok_ids"]
    np.savez(work / "moe_acts.npz", **save_dict)
    router["top_experts"] = top_experts
    router["top_experts_assignments"] = {str(e): int(len(ex_out[e]["pos"])) if e in ex_out else 0 for e in top_experts}
    router["expert_loads_sae_layer"] = {str(e): int(loads8[e]) for e in range(n_experts) if loads8[e] > 0}
    (work / "moe_router_analysis.json").write_text(json.dumps(router, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", work / "moe_router_analysis.json", work / "moe_acts.npz", flush=True)


if __name__ == "__main__":
    main()
