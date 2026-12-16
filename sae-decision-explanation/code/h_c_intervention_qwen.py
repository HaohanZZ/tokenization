"""H-C 因果干预（Qwen3-1.7B + Qwen SAE layer14）：

对正确回答的事实题，在 layer14 最后位置减去「答案所属语义类的 SAE 特征」的贡献：
    x' = x_last - Σ_{f∈F(class)} act_f(x) * W_dec[f]
看正确 token 的 logit/prob 是否显著下降、top-1 是否翻转。
对照：随机特征（同数量）、其他语义类的特征（同数量）。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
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
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    fmap = json.loads((ROOT / "artifacts" / "grounding_qwen3_L14_map.json").read_text(encoding="utf-8"))
    dom_class = np.array(fmap["dom_class"], dtype=np.int64)
    enr = np.array(fmap["enrichment"], dtype=np.float64)
    elig = np.array(fmap["eligible"], dtype=bool)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    sae = build_sae("cuda")
    W_dec = sae.W_dec.detach().float().to("cuda")  # (d_sae, d_in) in saelens convention

    prompts = [(f"The capital of {c} is", cap) for c, cap in CAPITALS] + \
              [(f"The chemical symbol for {e} is", s) for e, s in ELEMENTS]

    rng = np.random.default_rng(0)
    N_FEAT = 30
    results = []

    for prompt, expected in prompts:
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        inp = ids.to("cuda").unsqueeze(0)
        exp_ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
        if not exp_ids:
            continue
        exp_tok = int(exp_ids[0])

        with torch.no_grad():
            out = model(input_ids=inp, output_hidden_states=True)
            logits0 = out.logits[0, -1].float()
            pred = int(logits0.argmax())
            if pred != exp_tok:
                continue  # 只用模型答对的题
            probs0 = torch.softmax(logits0, -1)
            p0 = float(probs0[exp_tok])
            l0 = float(logits0[exp_tok])
            h14 = out.hidden_states[LAYER + 1][0, -1, :]  # (2048,)

        # 目标语义类：答案首 token 的类；无则退回到 prompt 里非 FUNC 的实词类
        seg = ids.tolist()
        target_cls = token_to_lex.get(exp_tok, 0)
        if target_cls in (0, 1):
            for t in seg:
                c = token_to_lex.get(int(t), 0)
                if c not in (0, 1):
                    target_cls = c
                    break
        if target_cls in (0, 1):
            continue
        cls_feats = np.where((dom_class == target_cls) & elig)[0]
        if len(cls_feats) < N_FEAT:
            continue
        cls_feats = cls_feats[np.argsort(-enr[cls_feats])[:N_FEAT]]
        # controls
        other_classes = [c for c in range(len(lexname_to_id)) if c not in (0, 1, target_cls)]
        ocls = int(rng.choice(other_classes))
        ofeats = np.where((dom_class == ocls) & elig)[0]
        ofeats = ofeats[np.argsort(-enr[ofeats])[:N_FEAT]] if len(ofeats) >= N_FEAT else None
        all_elig = np.where(elig)[0]
        rfeats = rng.choice(all_elig, size=N_FEAT, replace=False)

        with torch.no_grad():
            acts = sae.encode(h14.view(1, 1, -1)).view(-1).float()  # (d_sae,)

        def run_with_ablate(feats):
            delta = (acts[torch.tensor(feats, device="cuda")].unsqueeze(1) *
                     W_dec[torch.tensor(feats, device="cuda")]).sum(0)  # (2048,)
            h_new = h14 - delta
            layer = model.model.layers[LAYER]

            def hook(module, inputs, output):
                if isinstance(output, tuple):
                    hs = output[0].clone()
                    if hs.dim() == 3:
                        hs[0, -1, :] = h_new.to(hs.dtype)
                    else:
                        hs[-1, :] = h_new.to(hs.dtype)
                    return (hs,) + tuple(output[1:])
                hs = output.clone()
                if hs.dim() == 3:
                    hs[0, -1, :] = h_new.to(hs.dtype)
                else:
                    hs[-1, :] = h_new.to(hs.dtype)
                return hs

            handle = layer.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lo = model(input_ids=inp).logits[0, -1].float()
            finally:
                handle.remove()
            return lo

        def delta_metrics(lo):
            pr = torch.softmax(lo, -1)
            return float(logits0[exp_tok] - lo[exp_tok]), float(p0 - pr[exp_tok]), int(int(lo.argmax()) != exp_tok)

        d_cls = delta_metrics(run_with_ablate(cls_feats))
        d_rand = delta_metrics(run_with_ablate(rfeats))
        d_other = delta_metrics(run_with_ablate(ofeats)) if ofeats is not None else None
        results.append({"prompt": prompt, "expected": expected,
                        "class_ablation": d_cls, "random": d_rand, "other_class": d_other})

    def summarize(key):
        rows = [r for r in results if r.get(key) is not None]
        if not rows:
            return None
        dl = np.array([r[key][0] for r in rows])
        dp = np.array([r[key][1] for r in rows])
        fl = np.array([r[key][2] for r in rows])
        return {"n": len(rows), "mean_dlogit": float(dl.mean()), "mean_dprob": float(dp.mean()),
                "flip_rate": float(fl.mean())}

    out = {"n_correct_used": len(results),
           "class_ablation": summarize("class_ablation"),
           "random": summarize("random"),
           "other_class": summarize("other_class")}
    # 配对：aligned vs random
    if results:
        dl_cls = np.array([r["class_ablation"][0] for r in results])
        dl_rnd = np.array([r["random"][0] for r in results])
        out["paired_class_gt_random_frac"] = float((dl_cls > dl_rnd).mean())
    (ROOT / "artifacts" / "h_c_intervention_qwen.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
