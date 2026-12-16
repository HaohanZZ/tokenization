"""H-C（v2）语义类方向 steering：
对正确事实题，在 layer14 最后位置加 α * 语义类特征解码方向（top-30 类特征 W_dec 均值，单位化），
看正确 token 的 logit/prob 变化、top-1 翻转；对照 = 随机特征方向 / 其他类方向，同 α。

输出 artifacts/h_c_steer_qwen.json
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
    W_dec = sae.W_dec.detach().float().to("cuda")  # (d_sae, d_in)

    prompts = [(f"The capital of {c} is", cap) for c, cap in CAPITALS] + \
              [(f"The chemical symbol for {e} is", s) for e, s in ELEMENTS]

    rng = np.random.default_rng(0)
    N_FEAT = 30
    ALPHAS = [50.0, 200.0, 1000.0]
    rows = []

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
            if int(logits0.argmax()) != exp_tok:
                continue
            p0 = float(torch.softmax(logits0, -1)[exp_tok])
            l0 = float(logits0[exp_tok])
            h14 = out.hidden_states[LAYER + 1][0, -1, :]

        seg = ids.tolist()
        target_cls = token_to_lex.get(exp_tok, 0)
        if target_cls in (0, 1):
            for t in seg:
                c = token_to_lex.get(int(t), 0)
                if c not in (0, 1):
                    target_cls = c; break
        if target_cls in (0, 1):
            continue

        def dir_of(cls_id, feats):
            d = W_dec[torch.tensor(feats, device="cuda")].mean(0)
            return d / (d.norm() + 1e-9)

        cls_feats = np.where(dom_class == target_cls)[0]
        cls_feats = cls_feats[elig[cls_feats]]
        if len(cls_feats) < N_FEAT:
            continue
        cls_feats = cls_feats[np.argsort(-enr[cls_feats])[:N_FEAT]]
        d_cls = dir_of(target_cls, cls_feats)

        # controls
        other_classes = [c for c in range(len(lexname_to_id)) if c not in (0, 1, target_cls)]
        ocls = int(rng.choice(other_classes))
        of = np.where((dom_class == ocls) & elig)[0]
        of = of[np.argsort(-enr[of])[:N_FEAT]] if len(of) >= N_FEAT else None
        d_other = dir_of(ocls, of) if of is not None else None
        rf = rng.choice(np.where(elig)[0], size=N_FEAT, replace=False)
        d_rand = dir_of(-1, rf)

        layer = model.model.layers[LAYER]

        def steer(direction, alpha):
            def hook(module, inputs, output):
                if isinstance(output, tuple):
                    hs = output[0].clone()
                    if hs.dim() == 3:
                        hs[0, -1, :] = (h14 + alpha * direction).to(hs.dtype)
                    else:
                        hs[-1, :] = (h14 + alpha * direction).to(hs.dtype)
                    return (hs,) + tuple(output[1:])
                hs = output.clone()
                if hs.dim() == 3:
                    hs[0, -1, :] = (h14 + alpha * direction).to(hs.dtype)
                else:
                    hs[-1, :] = (h14 + alpha * direction).to(hs.dtype)
                return hs
            hd = layer.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lo = model(input_ids=inp).logits[0, -1].float()
            finally:
                hd.remove()
            return lo

        rec = {"prompt": prompt, "expected": expected, "class": target_cls}
        for a in ALPHAS:
            for name, d in (("class", d_cls), ("random", d_rand), ("other", d_other)):
                if d is None:
                    continue
                lo = steer(d, a)
                pr = torch.softmax(lo, -1)
                rec[f"{name}_a{a}"] = {
                    "dlogit": float(l0 - lo[exp_tok]),
                    "dprob": float(p0 - pr[exp_tok]),
                    "flip": int(int(lo.argmax()) != exp_tok),
                }
        rows.append(rec)

    out = {"n": len(rows), "alphas": ALPHAS, "summary": {}}
    for a in ALPHAS:
        for name in ("class", "random", "other"):
            vals = [r[f"{name}_a{a}"] for r in rows if f"{name}_a{a}" in r]
            if not vals:
                continue
            out["summary"][f"{name}_a{a}"] = {
                "n": len(vals),
                "mean_dlogit": float(np.mean([v["dlogit"] for v in vals])),
                "mean_dprob": float(np.mean([v["dprob"] for v in vals])),
                "flip_rate": float(np.mean([v["flip"] for v in vals])),
            }
    # paired: class vs random at each alpha
    for a in ALPHAS:
        cl = np.array([r.get(f"class_a{a}", {}).get("dlogit", np.nan) for r in rows])
        rn = np.array([r.get(f"random_a{a}", {}).get("dlogit", np.nan) for r in rows])
        m = ~np.isnan(cl) & ~np.isnan(rn)
        if m.any():
            out[f"paired_class_gt_random_a{a}"] = float((cl[m] > rn[m]).mean())
    (ROOT / "artifacts" / "h_c_steer_qwen.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
