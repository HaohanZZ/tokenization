"""实验三 EX05 补充（H4-3）：OLMoE 上的跨 prompt activation patching + SAE 子集 patching。

- 模型：/root/models/OLMoE（OLMoE-1B-7B-0924，16 层，64 experts top-8）
- 全局 residual SAE：/root/moe_work/global_sae.pt（layer 8, d_sae=16384, k=50）
- 数据：71 条首都题中模型答对者，循环配对 recipient i / donor i+1
- 层/位置：layer 4/8/12 × prelast/last 的残差 patching；
             layer 8 prelast/last 的 SAE 子集 patching（residual/all_union/class_donor/random/func）
- 输出：/root/moe_work/moe_causal_patching.json + /root/moe_work/moe_sae_dom_map.json（供记录/复现）
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP2_CODE = ROOT.parent / "实验二-SAE决策解释" / "code"
sys.path.insert(0, str(EXP2_CODE))
sys.path.insert(0, "/mnt/moe_exp")
MODEL_DIR = "/root/models/OLMoE"
LEX = "/mnt/moe_exp/token_to_lex_olmoe.json"
ACTS = "/root/moe_work/moe_acts.npz"
SAE_PT = "/root/moe_work/global_sae.pt"
LAYER = 8


def main():
    import numpy as np
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from h_b_factual_qwen import CAPITALS

    torch.manual_seed(0)
    lex = json.loads(Path(LEX).read_text(encoding="utf-8"))
    lexname_to_id = lex["lexname_to_id"]
    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in lex["token_to_lex"].items()}
    func_id = lexname_to_id.get("FUNC", 1)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True,
        use_kernels=False)
    model.config._experts_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # ---- build SAE from checkpoint ----
    ckpt = torch.load(SAE_PT, map_location="cpu", weights_only=False)
    d_sae, k = int(ckpt["d_sae"]), int(ckpt["k"])
    scale = float(ckpt["scale"])
    sae = nn.Module()
    sae.W_enc = nn.Parameter(ckpt["state_dict"]["W_enc"].float().cuda())
    sae.b_enc = nn.Parameter(ckpt["state_dict"]["b_enc"].float().cuda())
    sae.W_dec = nn.Parameter(ckpt["state_dict"]["W_dec"].float().cuda())
    sae.b_dec = nn.Parameter(ckpt["state_dict"]["b_dec"].float().cuda())
    W_dec = sae.W_dec.detach().float()

    def sae_encode(x_orig_float32):
        x = x_orig_float32 / scale
        pre = x @ sae.W_enc + sae.b_enc
        vals, idx = torch.topk(pre, k, dim=-1)
        vals = torch.relu(vals)
        acts = torch.zeros_like(pre).scatter_(1, idx, vals)
        return acts

    # ---- compute feature dominant semantic class map from saved activations ----
    from collections import Counter
    data = np.load(ACTS, allow_pickle=False)
    resid = data["resid"]; classes = data["classes"]
    N = len(resid)
    acts_all = []
    with torch.no_grad():
        for s in range(0, N, 4096):
            xb = torch.tensor(resid[s:s + 4096].astype(np.float32)).cuda()
            acts_all.append(sae_encode(xb).cpu().numpy().astype(np.float16))
    acts = np.concatenate(acts_all, 0)
    del acts_all
    cls = np.asarray(classes, dtype=np.int64)
    valid = cls != 0
    n_sem = int(valid.sum())
    a_v = acts[valid].astype(np.float32)
    c_v = cls[valid]
    Ktop = min(50, n_sem)
    idx = np.argpartition(a_v, -Ktop, axis=0)[-Ktop:, :]
    vals = np.take_along_axis(a_v, idx, axis=0)
    cls_top = np.take_along_axis(c_v[:, None].repeat(d_sae, axis=1), idx, axis=0)
    n_active_top = (vals > 0).sum(0)
    eligible = n_active_top >= 20
    uniq, cnts = np.unique(c_v, return_counts=True)
    prior = np.zeros(len(lexname_to_id), dtype=np.float64); prior[uniq] = cnts / cnts.sum()
    dom_cls = np.zeros(d_sae, dtype=np.int64); enr = np.zeros(d_sae, dtype=np.float64)
    for f in np.where(eligible)[0]:
        m = vals[:, f] > 0
        cc = cls_top[m, f]
        bc = np.bincount(cc, minlength=len(prior))
        d = int(bc.argmax()); dom_cls[f] = d
        enr[f] = (bc[d] / max(1, len(cc))) / max(prior[d], 1e-12)
    dom_map = {"dom_class": dom_cls.tolist(), "eligibility": eligible.tolist(),
               "enrichment": enr.tolist(), "id_to_lex": {str(k): v for k, v in id_to_lex.items()}}
    Path("/root/moe_work/moe_sae_dom_map.json").write_text(json.dumps(dom_map), encoding="utf-8")
    print(f"SAE dom map computed: eligible={int(eligible.sum())}/{d_sae} n_sem={n_sem}", flush=True)
    del acts

    # ---- collect correct capital items + hidden states at layers 4/8/12 ----
    HS_LAYERS = [4, 8, 12]
    store = {}

    def make_layer_hook(L):
        def hook(module, inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            store[L] = t.detach().cpu()
        return hook

    hooks = [model.model.layers[L].register_forward_hook(make_layer_hook(L)) for L in HS_LAYERS]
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
            out = model(input_ids=inp, use_cache=False)
            lg = out.logits[0, -1].float()
            if int(lg.argmax()) != exp_tok:
                continue
            if len(ids) < 2:
                continue
            items.append({
                "prompt": prompt, "cap": cap, "exp_tok": exp_tok, "ids": ids.tolist(),
                "hidden": {L: store[L][0].float() for L in HS_LAYERS},
            })
    for h in hooks:
        h.remove()
    n = len(items)
    pairs = [(i, (i + 1) % n) for i in range(n) if items[(i + 1) % n]["exp_tok"] != items[i]["exp_tok"]]
    print(f"correct capital items={n} pairs={len(pairs)}", flush=True)
    if n < 4:
        print("not enough correct items; abort")
        return

    def run_patch(rec, h_new, layer, pos):
        inp = torch.tensor([rec["ids"]], device="cuda")
        layer_mod = model.model.layers[layer]

        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            t = output[0] if is_tuple else output
            t2 = t.clone()
            if t2.dim() == 3:
                t2[0, pos, :] = h_new.to(t2.dtype)
            else:
                t2[pos, :] = h_new.to(t2.dtype)
            return (t2,) + tuple(output[1:]) if is_tuple else t2

        hd = layer_mod.register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = model(input_ids=inp, use_cache=False).logits[0, -1].float()
        finally:
            hd.remove()
        pred = int(logits.argmax())
        dl = float(logits[rec["_donor_tok"]].item())
        dp = float(torch.softmax(logits, dim=-1)[rec["_donor_tok"]].item())
        return pred, dl, dp

    rng = np.random.default_rng(0)
    POS = {"prelast": -2, "last": -1}
    # residual sweep layers
    res_sweep = {}
    for L in HS_LAYERS:
        for pname, pidx in POS.items():
            flips = 0; total = 0; dls = []
            for ri, di in pairs:
                rec, don = items[ri], items[di]
                rec = dict(rec); rec["_donor_tok"] = don["exp_tok"]
                hB = don["hidden"][L][pidx].float()
                pred, dl, dp = run_patch(rec, hB, L, pidx)
                total += 1; flips += int(pred == don["exp_tok"]); dls.append(dl)
            key = f"L{L}_{pname}"
            res_sweep[key] = {"flip": flips, "total": total, "flip_rate": flips / max(1, total),
                              "mean_donor_logit": float(np.mean(dls)) if dls else None}
            print(key, res_sweep[key], flush=True)

    # SAE subset patching at layer 8
    CONDITIONS = ["residual", "all_union", "class_donor", "random", "func"]
    sae_res = {}
    for pname, pidx in POS.items():
        stats = {c: {"flip": 0, "total": 0, "dl": [], "dp": [], "nf": []} for c in CONDITIONS}
        for ri, di in pairs:
            rec, don = items[ri], items[di]
            rec = dict(rec); rec["_donor_tok"] = don["exp_tok"]
            hA = rec["hidden"][LAYER][pidx].float().cuda()
            hB = don["hidden"][LAYER][pidx].float().cuda()
            with torch.no_grad():
                aA = sae_encode(hA.unsqueeze(0))[0].float()
                aB = sae_encode(hB.unsqueeze(0))[0].float()
            union_t = torch.nonzero((aA > 0) | (aB > 0), as_tuple=False).view(-1)
            union = union_t.cpu().numpy()
            if len(union) == 0:
                continue
            ans_cls_name = id_to_lex.get(token_to_lex.get(don["exp_tok"], 0), "noun.location")
            tcls = lexname_to_id.get(ans_cls_name, lexname_to_id.get("noun.location", 0))
            cls_set = [int(f) for f in union if dom_cls[int(f)] == tcls]
            func_set = [int(f) for f in union if dom_cls[int(f)] == func_id]
            rand_n = len(cls_set) if cls_set else min(10, len(union))
            pool = [int(f) for f in union if int(f) not in set(cls_set)]
            rand_set = list(rng.choice(pool, size=min(rand_n, len(pool)), replace=False)) if pool and rand_n > 0 else []

            def patch_feats(S):
                if not S:
                    return None
                ft = torch.tensor(S, device="cuda", dtype=torch.long)
                delta = ((aB[ft] - aA[ft]).unsqueeze(1) * W_dec[ft]).sum(0) * scale
                return hA + delta

            h_map = {"residual": hB, "all_union": patch_feats([int(f) for f in union]),
                     "class_donor": patch_feats(cls_set), "random": patch_feats(rand_set),
                     "func": patch_feats(func_set)}
            for cname in CONDITIONS:
                if h_map[cname] is None:
                    continue
                pred, dl, dp = run_patch(rec, h_map[cname], LAYER, pidx)
                st = stats[cname]
                st["total"] += 1; st["flip"] += int(pred == don["exp_tok"])
                st["dl"].append(dl); st["dp"].append(dp)
                st["nf"].append(len(union) if cname == "all_union" else len(cls_set) if cname == "class_donor"
                                else len(rand_set) if cname == "random" else len(func_set) if cname == "func" else 1)
        outrows = {}
        for cname, st in stats.items():
            nn_ = max(1, st["total"])
            outrows[cname] = {"n": st["total"], "flip": st["flip"], "flip_rate": st["flip"] / nn_,
                              "mean_donor_logit": float(np.mean(st["dl"])) if st["dl"] else None,
                              "mean_donor_prob": float(np.mean(st["dp"])) if st["dp"] else None,
                              "mean_n_feats": float(np.mean(st["nf"])) if st["nf"] else None}
        sae_res[f"L{LAYER}_{pname}"] = outrows
        print(f"SAE L{LAYER}_{pname}", {c: round(outrows[c]["flip_rate"], 3) for c in CONDITIONS}, flush=True)

    out = {"meta": {"model": "allenai/OLMoE-1B-7B-0924", "sae": "custom global residual TopK SAE L8 (d_sae=16384,k=50)",
                    "lex": Path(LEX).name, "n_correct_capitals": n, "n_pairs": len(pairs),
                    "seed": 0, "layer_sae": LAYER, "batch_note": "residual sweep layers 4/8/12; SAE subset at layer 8"},
           "residual_sweep": res_sweep, "sae_subset_patching": sae_res}
    Path("/root/moe_work/moe_causal_patching.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2)[:3000], flush=True)


if __name__ == "__main__":
    main()
