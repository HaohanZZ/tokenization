"""H-C v3：在实体 token 位置消融「活跃且属于目标语义类」的 SAE 特征（因果干预）。

对正确事实题：
1. 找实体 token 位置（属于目标语义类的位置）
2. 在 layer14 该位置取 resid → SAE encode → 活跃特征 (TopK 50)
3. 选 active 且 dom_class==目标类 的特征 F_class；对照 F_rand（同数量随机活跃）、F_func（同数量 FUNC 活跃）
4. 消融：x' = x - Σ_{f∈F} act_f * W_dec[f]，看答案 logit/prob 变化与 top-1 翻转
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
    from h_b_factual_qwen import CAPITALS, ELEMENTS
    from ground_qwen import build_sae, LAYER

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id2lex = {v: k for k, v in lexname_to_id.items()}
    t2l = {int(k): v for k, v in ttl["token_to_lex"].items()}
    fm = json.loads((ROOT / "artifacts" / "grounding_qwen3_L14_map.json").read_text(encoding="utf-8"))
    dom = np.array(fm["dom_class"], dtype=np.int64)
    elig = np.array(fm["eligible"], dtype=bool)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    sae = build_sae("cuda")
    W_dec = sae.W_dec.detach().float()
    layer = model.model.layers[LAYER]

    prompts = [(f"The capital of {c} is", cap) for c, cap in CAPITALS] + \
              [(f"The chemical symbol for {e} is", s) for e, s in ELEMENTS]

    rng = np.random.default_rng(0)
    results = []

    for prompt, expected in prompts:
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        inp = ids.unsqueeze(0).to("cuda")
        exp_ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
        if not exp_ids:
            continue
        exp_tok = int(exp_ids[0])
        with torch.no_grad():
            out = model(input_ids=inp, output_hidden_states=True)
            logits0 = out.logits[0, -1].float()
            if int(logits0.argmax()) != exp_tok:
                continue
            p0 = float(torch.softmax(logits0, -1)[exp_tok])
            l0 = float(logits0[exp_tok])
            hs = out.hidden_states[LAYER + 1]  # (1,T,D)
            h = hs[0].clone()

        seg = ids.tolist()
        # 目标语义类：实体 token 的类（取 prompt 中最后一个非 FUNC/NONE 词）
        target_cls = 0; pos = -1
        for i, t in enumerate(seg):
            c = t2l.get(int(t), 0)
            if c not in (0, 1):
                target_cls = c; pos = i
        if target_cls in (0, 1) or pos < 0:
            continue

        with torch.no_grad():
            acts = sae.encode(h[pos].view(1, 1, -1)).view(-1).float()  # (d_sae,)
        active = torch.nonzero(acts > 0, as_tuple=False).view(-1).cpu().numpy()
        if len(active) == 0:
            continue
        cls_f = [f for f in active if dom[f] == target_cls]
        func_f = [f for f in active if dom[f] == 1]
        if len(cls_f) < 3:
            continue
        n = len(cls_f)
        func_use = func_f[:n] if len(func_f) >= n else list(rng.choice(active, size=n, replace=False))
        rand_use = list(rng.choice([f for f in active if f not in set(cls_f)], size=min(n, len(active) - len(cls_f)),
                                   replace=False))

        def ablate(feats):
            ft = torch.tensor(list(feats), device="cuda", dtype=torch.long)
            delta = (acts[ft].unsqueeze(1) * W_dec[ft]).sum(0)  # (D,)
            h_new = (h[pos] - delta).to(h.dtype)

            def hook(module, inputs, output):
                if isinstance(output, tuple):
                    t = output[0].clone()
                    if t.dim() == 3:
                        t[0, pos, :] = h_new
                    else:
                        t[pos, :] = h_new
                    return (t,) + tuple(output[1:])
                t = output.clone()
                if t.dim() == 3:
                    t[0, pos, :] = h_new
                else:
                    t[pos, :] = h_new
                return t

            hd = layer.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lo = model(input_ids=inp).logits[0, -1].float()
            finally:
                hd.remove()
            pr = torch.softmax(lo, -1)
            return {"dlogit": float(l0 - lo[exp_tok]), "dprob": float(p0 - pr[exp_tok]),
                    "flip": int(int(lo.argmax()) != exp_tok)}

        results.append({"prompt": prompt, "expected": expected, "target_class": id2lex.get(target_cls),
                        "n_cls_active": n,
                        "class": ablate(cls_f), "random": ablate(rand_use), "func": ablate(func_use)})

    def summ(k):
        rows = [r[k] for r in results]
        if not rows:
            return None
        return {"n": len(rows),
                "mean_dlogit": float(np.mean([x["dlogit"] for x in rows])),
                "mean_dprob": float(np.mean([x["dprob"] for x in rows])),
                "flip_rate": float(np.mean([x["flip"] for x in rows]))}

    out = {"n": len(results), "class": summ("class"), "random": summ("random"), "func": summ("func")}
    if results:
        cl = np.array([r["class"]["dlogit"] for r in results])
        rn = np.array([r["random"]["dlogit"] for r in results])
        fn = np.array([r["func"]["dlogit"] for r in results])
        out["paired_class_gt_random"] = float((cl > rn).mean())
        out["paired_class_gt_func"] = float((cl > fn).mean())
    (ROOT / "artifacts" / "h_c_ablate_active_qwen.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
