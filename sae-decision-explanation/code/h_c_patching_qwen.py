"""H-C 补强：跨 prompt activation patching（Qwen3-1.7B + SAE L14）。

1) 残差 patching：把 donor（另一题）在 layer L、位置 p 的 hidden state 替换进 recipient 前向，
   看 recipient 的 top-1 是否翻成 donor 的答案（flip-to-donor）。层扫描 × 位置扫描。
2) SAE 特征子集 patching（在最优层/位置）：只替换特征差异子集
   h' = h_A + Σ_{f∈S}(act_B[f]-act_A[f])·W_dec[f]
   S = union 活跃 / 类对齐（donor 答案类）/ 随机子集 / FUNC 子集。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

MODEL_DIR = "F:/models/qwen3-1.7b"


def main():
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from h_b_factual_qwen import CAPITALS
    from ground_qwen import build_sae, LAYER

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    fmap = json.loads((ROOT / "artifacts" / "grounding_qwen3_L14_map.json").read_text(encoding="utf-8"))
    dom = np.array(fmap["dom_class"], dtype=np.int64)
    elig = np.array(fmap["eligible"], dtype=bool)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    sae = build_sae("cuda")
    W_dec = sae.W_dec.detach().float()
    LAYERS = [0, 4, 8, 12, 14, 16, 20, 24, 27]

    # 收集答对的首都题（记录 token、答案 token、hidden states）
    items = []
    with torch.no_grad():
        for country, cap in CAPITALS:
            prompt = f"The capital of {country} is"
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            exp_ids = tok(" " + cap, add_special_tokens=False)["input_ids"]
            if not exp_ids:
                continue
            exp_tok = int(exp_ids[0])
            inp = ids.unsqueeze(0).to("cuda")
            out = model(input_ids=inp, output_hidden_states=True)
            lg = out.logits[0, -1].float()
            if int(lg.argmax()) != exp_tok:
                continue
            if len(ids) < 2:
                continue
            items.append({
                "prompt": prompt, "cap": cap, "exp_tok": exp_tok,
                "ids": ids.tolist(),
                "hidden": [out.hidden_states[L + 1][0].clone() for L in range(28)],  # after block L
            })
    print(f"correct capital items: {len(items)}", flush=True)

    # 配对：recipient i 用 donor = i+1（mod n），只保留答案不同的对（答案都不同）
    pairs = [(i, (i + 1) % len(items)) for i in range(len(items))]
    positions = {"last": -1, "prelast": -2}

    # ---------- 1) residual patching layer/position sweep ----------
    sweep = {}
    for L in LAYERS:
        for pname, pidx in positions.items():
            flips = 0; total = 0
            layer_mod = model.model.layers[L]
            for ri, di in pairs:
                rec = items[ri]; don = items[di]
                if len(don["ids"]) < 2 or len(rec["ids"]) < 2:
                    continue
                if don["exp_tok"] == rec["exp_tok"]:
                    continue
                inp = torch.tensor([rec["ids"]], device="cuda")
                h_don = don["hidden"][L][pidx].to("cuda")
                pos = pidx

                def hook(module, inputs, output):
                    if isinstance(output, tuple):
                        t = output[0].clone()
                        if t.dim() == 3:
                            t[0, pos, :] = h_don.to(t.dtype)
                        else:
                            t[pos, :] = h_don.to(t.dtype)
                        return (t,) + tuple(output[1:])
                    t = output.clone()
                    if t.dim() == 3:
                        t[0, pos, :] = h_don.to(t.dtype)
                    else:
                        t[pos, :] = h_don.to(t.dtype)
                    return t
                hd = layer_mod.register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        lo = model(input_ids=inp).logits[0, -1].float()
                finally:
                    hd.remove()
                pred = int(lo.argmax())
                total += 1
                if pred == don["exp_tok"]:
                    flips += 1
            sweep[f"L{L}_{pname}"] = {"flip": flips, "total": total,
                                      "flip_rate": flips / max(1, total)}
            print(f"L{L:>2} {pname:<7} flip {flips}/{total} = {flips/max(1,total):.2f}", flush=True)

    # SAE 是 layer14 的，特征子集 patching 固定在 L14_prelast（残差 patch 92%）
    best_key = "L14_prelast"
    best_L = LAYER
    best_pos_name = "prelast"
    best_pos = positions[best_pos_name]
    print("best:", best_key, sweep[best_key], flush=True)

    # ---------- 2) SAE feature-subset patching at best layer/position ----------
    rng = np.random.default_rng(0)
    target_cls = lexname_to_id.get("noun.location", 0)
    subset_stats = {k: {"flip": 0, "total": 0} for k in ("all", "class", "random", "func")}
    layer_mod = model.model.layers[best_L]

    for ri, di in pairs:
        rec = items[ri]; don = items[di]
        if don["exp_tok"] == rec["exp_tok"]:
            continue
        hA = rec["hidden"][best_L][best_pos].float()
        hB = don["hidden"][best_L][best_pos].float()
        with torch.no_grad():
            aA = sae.encode(hA.view(1, 1, -1)).view(-1).float()
            aB = sae.encode(hB.view(1, 1, -1)).view(-1).float()
        union = torch.nonzero((aA > 0) | (aB > 0), as_tuple=False).view(-1).cpu().numpy()
        if len(union) == 0:
            continue
        cls_set = [f for f in union if dom[f] == target_cls]
        func_set = [f for f in union if dom[f] == 1]
        rand_n = max(1, len(cls_set)) if len(cls_set) > 0 else min(10, len(union))
        rand_set = list(rng.choice([f for f in union if f not in set(cls_set)],
                                   size=min(rand_n, max(1, len(set(union) - set(cls_set)))),
                                   replace=False))
        subsets = {"all": list(union), "class": cls_set, "random": rand_set, "func": func_set}

        inp = torch.tensor([rec["ids"]], device="cuda")
        for name, S in subsets.items():
            if not S:
                continue
            ft = torch.tensor(list(S), device="cuda", dtype=torch.long)
            delta = ((aB[ft] - aA[ft]).unsqueeze(1) * W_dec[ft]).sum(0)
            h_new = (hA + delta).to(torch.bfloat16)

            def hook(module, inputs, output):
                if isinstance(output, tuple):
                    t = output[0].clone()
                    if t.dim() == 3:
                        t[0, best_pos, :] = h_new
                    else:
                        t[best_pos, :] = h_new
                    return (t,) + tuple(output[1:])
                t = output.clone()
                if t.dim() == 3:
                    t[0, best_pos, :] = h_new
                else:
                    t[best_pos, :] = h_new
                return t
            hd = layer_mod.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lo = model(input_ids=inp).logits[0, -1].float()
            finally:
                hd.remove()
            subset_stats[name]["total"] += 1
            if int(lo.argmax()) == don["exp_tok"]:
                subset_stats[name]["flip"] += 1

    for k, v in subset_stats.items():
        v["flip_rate"] = v["flip"] / max(1, v["total"])

    out = {"n_correct_items": len(items), "sweep": sweep,
           "best": best_key, "best_flip_rate": sweep[best_key]["flip_rate"],
           "feature_subset_patching": subset_stats}
    (ROOT / "artifacts" / "h_c_patching_qwen.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best": best_key, "subset": subset_stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
